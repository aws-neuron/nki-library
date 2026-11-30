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

"""Fused optional residual add + RMSNorm + MX quantization kernel optimized for token generation (decoding) phase."""

import os as _os
from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl

from ..mlp.mlp_tkg.projection_mx_constants import _q_width
from ..quantization.fp8_quantize import row_quantization, static_quantization
from ..utils.dma_names import dma_name, inst_name
from ..utils.engine_pin import freeze_dge_mode, freeze_engine
from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import div_ceil
from ..utils.stream_shuffle_broadcast import stream_shuffle_broadcast
from .norm_tkg_utils import _1B_XPOSE_PSUM_STEP, _MX_SCALE_DTYPE, _UINT8_TP_VIEW_DTYPE, validate_rmsnorm_mx_quantize_tkg

# Scales per H512 tile kept in the compact-scale packed row: 4 quadrants x 4 leading partitions.
_COMPACT_SCALES_PER_H512 = 16


@nki.jit
def rmsnorm_mx_quantize_tkg(
    input: nl.NkiTensor,
    gamma: nl.NkiTensor,
    output: nl.NkiTensor,
    output_quant: Optional[nl.NkiTensor] = None,
    output_scale: Optional[nl.NkiTensor] = None,
    residual: Optional[nl.NkiTensor] = None,
    output_residual: Optional[nl.NkiTensor] = None,
    eps: float = 1e-6,
    hidden_actual: Optional[int] = None,
    hidden_dim_tp: bool = True,
    gate_up_in_scale: Optional[nl.NkiTensor] = None,
    output_input_dequant_scale: Optional[nl.NkiTensor] = None,
    is_row_quant: bool = False,
    is_static_mx: bool = False,
    output_row_dequant_scale: Optional[nl.NkiTensor] = None,
    skip_output_gather: bool = False,
    input_rows_sb: Optional[nl.NkiTensor] = None,
):
    """
    Fused residual add (optional) + RMSNorm + optional MX/static/row quantization for token generation.

    input_rows_sb (optional, hidden_dim_tp only, no residual, single BxS tile): the same values as
    ``input`` already resident in SBUF as [BxS, H] rows. The [H0, BxS, H1] tile is then built on chip
    (H1 PE transposes + one PSUM->SBUF copy) instead of the HBM dma_transpose of ``input``.

    When output_quant=None, performs RMSNorm (+ optional residual add) only, producing bf16 output
    without any quantization. This mode is used by STATIC_MX all-expert to defer quantization
    to the per-expert loop downstream.

    Dimensions:
        B: Batch size
        S: Sequence length
        H: Hidden dimension size
        H0: Partition dimension (128)
        H1: H // H0

    Args:
        input (nl.NkiTensor): [B, S, H], Input tensor on HBM.
        gamma (nl.NkiTensor): [1, H], RMSNorm scaling weights on HBM.
        output (nl.NkiTensor): [H0, B*S, H1], FP16/BF16 output tensor in SBUF.
        output_quant (Optional[nl.NkiTensor]): [H0, H/512, B*S], FP8x4 quantized output tensor in HBM or SBUF,
            or [B*S, H + H/4] FP8 quantized output tensor in HBM (packed layout).
            When None, quantization is skipped entirely (bf16-only output mode).
        output_scale (Optional[nl.NkiTensor]): [H0, H/512, B*S], MX scale output tensor in SBUF.
            Expected to be None when output_quant is None or when packed layout is used.
        residual (Optional[nl.NkiTensor]): [B, S, H], Optional residual tensor for fused add on HBM.
        output_residual (Optional[nl.NkiTensor]): [B*S, H], Optional output for residual add result on HBM.
        eps (float): Epsilon for numerical stability. Default is 1e-6.
        hidden_actual (Optional[int]): Actual hidden dimension for padded inputs. Default is None (uses H).
        hidden_dim_tp (bool): If True, H dimension view is (H/128, 128). Default is True.
        gate_up_in_scale (Optional[nl.NkiTensor]): [E_L, 1], Per-tensor FP8 dequant scale for STATIC_MX.
            When provided (with output_quant != None), uses software static_quantization instead of
            hardware nisa.quantize_mx. Produces dummy MX scales (127 = 1.0) and FP8 quantized output.
        output_input_dequant_scale (Optional[nl.NkiTensor]): [pmax, 1], Pre-allocated SBUF buffer for
            the broadcast input dequant scale. Required when gate_up_in_scale is provided.
        is_row_quant (bool): If True, uses per-token row_quantization instead of static_quantization.
            Produces per-token dequant scales and dummy MX scales (127 = 1.0). Default is False.
        is_static_mx (bool): If True, indicates STATIC_MX quantization mode. When True with
            gate_up_in_scale provided, uses software static_quantization. Default is False.
        output_row_dequant_scale (Optional[nl.NkiTensor]): [pmax, B*S, 1], Pre-allocated SBUF buffer for
            per-token dequant scales. Required when is_row_quant is True. Populated with per-token
            scales from row_quantization, with LNC sendrecv exchange across cores.

    Returns:
        None. Results are written to pre-allocated output tensors:
            - output: always populated with bf16 RMSNorm result
            - output_quant/output_scale: populated when output_quant is not None
            - output_residual: populated when residual is provided

    Notes:
        - Requires LNC=2 sharding configuration
        - Output tensors must be pre-allocated
        - When output_quant=None, only bf16 output and optional residual are produced
        - When output_scale is not provided (packed layout), QMX output and scales are transposed
          from [H0, num_H512_tiles, shard_size] to [pmax, n_tiles, H] and [pmax, n_tiles, H/4] and concatenated
          into output_quant [B*S, H + H/4] in HBM.

    Pseudocode:
        # For each token tile:
        hidden = input + residual  # if residual provided
        squared = hidden ** 2
        rms = sqrt(mean(squared) + eps)
        normalized = (hidden * gamma) / rms
        output = normalized

        # Quantization (skipped when output_quant=None):
        if output_quant is None:
            pass  # bf16-only mode
        elif is_row_quant:
            output_quant = row_quantize(output)       # per-token FP8 + dequant scales
        elif is_static_mx:
            output_quant = static_quantize(output)    # per-tensor FP8 + dummy MX scales
        else:
            output_quant, output_scale = quantize_mx(output)  # hardware MX quantization

        # Gather results across LNC cores
        # If packed layout: transpose and concatenate [quant | scales] -> [B*S, H + H/4] in HBM
    """

    # Step 1: Configuration, validation
    dims, cfg = validate_rmsnorm_mx_quantize_tkg(
        input_shape=input.shape,
        gamma_shape=gamma.shape,
        output_shape=output.shape,
        output_quant_dtype=output_quant.dtype if output_quant != None else None,
        output_quant_shape=output_quant.shape if output_quant != None else None,
        output_quant_buffer=output_quant.buffer if output_quant != None else None,
        output_scale_shape=output_scale.shape if output_scale != None else None,
        output_scale_buffer=output_scale.buffer if output_scale != None else None,
        output_dtype=output.dtype,
        eps=eps,
        hidden_actual=hidden_actual,
        hidden_dim_tp=hidden_dim_tp,
        has_residual=residual != None,
        residual_shape=residual.shape if residual != None else None,
        has_output_residual=output_residual != None,
        output_residual_shape=output_residual.shape if output_residual != None else None,
        is_static_mx=is_static_mx,
        has_output_input_dequant_scale=output_input_dequant_scale != None,
    )

    # Step 2: Allocate buffers, load weights/constants
    residual_sb = (
        nl.ndarray((dims.H0, cfg.shard_size, dims.H1), dtype=residual.dtype, buffer=nl.sbuf)
        if cfg.is_residual_add
        else None
    )
    gamma_sb = nl.ndarray((dims.H0, dims.H1), dtype=gamma.dtype, buffer=nl.sbuf)
    zero_bias = nl.ndarray((dims.H0, 1), dtype=dims.inter_dtype, buffer=nl.sbuf)
    reduction_const_matrix = nl.ndarray((dims.H0, dims.H0), dtype=dims.inter_dtype, buffer=nl.sbuf)
    eps_loaded = nl.ndarray((dims.H0, 1), dtype=dims.inter_dtype, buffer=nl.sbuf)

    if output_quant == None:
        output_quant_sb = None
        output_scale_sb = None
    elif cfg.is_output_quant_in_sbuf:
        output_quant_sb = output_quant
        output_scale_sb = output_scale
    else:
        output_quant_sb = nl.ndarray(
            (dims.H0, dims.num_H512_tiles, cfg.shard_size), dtype=cfg.qmx_output_dtype, buffer=nl.sbuf
        )
        output_scale_sb = nl.ndarray(
            (dims.H0, dims.num_H512_tiles, cfg.shard_size), dtype=_MX_SCALE_DTYPE, buffer=nl.sbuf
        )

    nisa.memset(zero_bias, value=0.0, name=inst_name("prequant_zero_bias_memset"))
    nisa.memset(reduction_const_matrix, value=1.0, name=inst_name("prequant_reduction_const_memset"))
    nisa.memset(eps_loaded, value=cfg.eps, name=inst_name("prequant_eps_memset"))

    # Load gamma with transpose: (1, H) -> (H) -> (H1, H0) -> (H0, H1)
    gamma_hbm = gamma.flatten_dims(start_dim=0, end_dim=1)
    gamma_hbm_view = gamma_hbm.reshape_dim(dim=0, shape=[dims.H1, dims.H0]).expand_dim(dim=1).expand_dim(dim=1)
    gamma_sb_view = gamma_sb.expand_dim(dim=1).expand_dim(dim=1)
    nisa.dma_transpose(dst=gamma_sb_view, src=gamma_hbm_view, name=dma_name("prequant_gamma_load"))

    # STATIC_MX pre-quantization for E_L=1 case (currently not used): Load and broadcast input dequant scale once before tile loop.
    # When gate_up_in_scale=None for STATIC_MX, quantization is skipped (handled per-expert downstream in expert MLP loop).
    if cfg.is_static_mx and gate_up_in_scale != None:
        nisa.dma_copy(
            dst=output_input_dequant_scale[:1, :],
            src=gate_up_in_scale[0:1, :],
            name=dma_name("prequant_input_dequant_scale_load"),
        )
        stream_shuffle_broadcast(src=output_input_dequant_scale, dst=output_input_dequant_scale)

    # Reshape HBM views for loading with NkiTensor
    residual_hbm_view = residual.reshape((dims.B * dims.S * dims.H1, dims.H0)) if cfg.is_residual_add else None
    input_hbm_view = input.reshape((dims.B * dims.S * dims.H1, dims.H0))

    # Step 3: Process tiles - Residual Add + RMSNorm + MX Quantization
    for bxs_tile_idx in range(cfg.num_BxS_tiles):
        # Step 3.1: Indexing, allocations
        tile_BxS_start_idx = bxs_tile_idx * cfg.BxS_tile_size
        tile_BxS_offset = cfg.BxS_offset + tile_BxS_start_idx
        hbm_tile_offset = tile_BxS_offset * dims.H1
        tile_BxS_slice_local = nl.ds(tile_BxS_start_idx, cfg.BxS_tile_size)
        tile_BxS_slice_with_offset = nl.ds(tile_BxS_offset, cfg.BxS_tile_size)

        input_tile_sb = nl.ndarray((dims.H0, cfg.BxS_tile_size, dims.H1), dtype=input.dtype, buffer=nl.sbuf)
        output_tile_swizzled = nl.ndarray(
            (dims.H0, dims.num_H512_tiles, cfg.BxS_tile_size, _q_width), dtype=output.dtype, buffer=nl.sbuf
        )

        # Step 3.2: Load input, optionally compute residual
        if input_rows_sb is not None:
            kernel_assert(
                hidden_dim_tp and not cfg.is_residual_add and cfg.num_BxS_tiles == 1 and cfg.BxS_offset == 0,
                "input_rows_sb needs hidden_dim_tp, no residual add and a single unsharded BxS tile",
            )
            hidden_sb = _transpose_rows_on_chip(dims, cfg, input_rows_sb, input_tile_sb)
        else:
            hidden_sb = _load_hidden_compute_residual(
                dims=dims,
                cfg=cfg,
                input_hbm_view=input_hbm_view,
                residual_hbm_view=residual_hbm_view,
                input_tile_sb=input_tile_sb,
                residual_sb=residual_sb,
                hbm_tile_offset=hbm_tile_offset,
                tile_BxS_start_idx=tile_BxS_start_idx,
                residual_tile_BxS_slice=tile_BxS_slice_local,
            )

        # Step 3.3: Compute RMSNorm
        _compute_rmsnorm(
            dims=dims,
            cfg=cfg,
            hidden_sb=hidden_sb,
            input_tile_sb=input_tile_sb,
            output=output,
            gamma_sb=gamma_sb,
            zero_bias=zero_bias,
            reduction_const_matrix=reduction_const_matrix,
            eps_loaded=eps_loaded,
            output_tile_BxS_slice=tile_BxS_slice_with_offset,
            tile_idx=bxs_tile_idx,
        )

        # Step 3.4: Swizzle and MX quantize (skipped when output_quant=None for STATIC_MX bf16-only output)
        if output_quant != None:
            _swizzle_quantize_mx(
                dims=dims,
                cfg=cfg,
                output=output,
                output_tile_swizzled=output_tile_swizzled,
                output_quant=output_quant,
                output_quant_sb=output_quant_sb,
                output_scale=output_scale,
                output_scale_sb=output_scale_sb,
                output_input_dequant_scale=output_input_dequant_scale,
                output_tile_BxS_slice=tile_BxS_slice_with_offset,
                quant_tile_BxS_slice=tile_BxS_slice_with_offset
                if cfg.is_output_quant_in_sbuf
                else tile_BxS_slice_local,
                is_row_quant=is_row_quant,
                output_row_dequant_scale=output_row_dequant_scale,
                tile_BxS_offset=tile_BxS_offset,
            )

    # Step 4: Gather unquantized output across LNC cores
    # Skip when downstream router_topk also shards on BxS — each NC only needs its own shard.
    if cfg.do_shard and not skip_output_gather:
        send_to_rank = recv_from_rank = 1 - cfg.shard_id
        # Exchange the non-quantized output so both NCs have complete data for router_topk
        nisa.sendrecv(
            send_to_rank=send_to_rank,
            recv_from_rank=recv_from_rank,
            src=output[0 : dims.H0, nl.ds(cfg.BxS_offset, cfg.shard_size), 0 : dims.H1],
            dst=output[0 : dims.H0, nl.ds((1 - cfg.shard_id) * cfg.shard_size, cfg.shard_size), 0 : dims.H1],
            pipe_id=0,
            name=inst_name("prequant_output_gather_sendrecv"),
        )

    # Step 5: Gather output_quant and output_scale across NCs
    # When output is in SBUF, gather with sendrecv (skip when output_quant=None)
    if output_quant != None and cfg.is_output_quant_in_sbuf and cfg.do_shard:
        send_to_rank = recv_from_rank = 1 - cfg.shard_id
        nisa.sendrecv(
            send_to_rank=send_to_rank,
            recv_from_rank=recv_from_rank,
            src=output_quant[0 : dims.H0, 0 : dims.num_H512_tiles, nl.ds(cfg.BxS_offset, cfg.shard_size)],
            dst=output_quant[
                0 : dims.H0, 0 : dims.num_H512_tiles, nl.ds((1 - cfg.shard_id) * cfg.shard_size, cfg.shard_size)
            ],
            pipe_id=1,
            name=inst_name("prequant_quant_gather_sendrecv"),
        )
        nisa.sendrecv(
            send_to_rank=send_to_rank,
            recv_from_rank=recv_from_rank,
            src=output_scale[0 : dims.H0, 0 : dims.num_H512_tiles, nl.ds(cfg.BxS_offset, cfg.shard_size)],
            dst=output_scale[
                0 : dims.H0, 0 : dims.num_H512_tiles, nl.ds((1 - cfg.shard_id) * cfg.shard_size, cfg.shard_size)
            ],
            pipe_id=2,
            name=inst_name("prequant_scale_gather_sendrecv"),
        )
        # ROW_MX: exchange per-token dequant scales across LNC cores
        if is_row_quant and output_row_dequant_scale is not None:
            dequant_flat = output_row_dequant_scale.reshape((dims.pmax, dims.BxS))
            nisa.sendrecv(
                send_to_rank=send_to_rank,
                recv_from_rank=recv_from_rank,
                src=dequant_flat[:, nl.ds(cfg.BxS_offset, cfg.shard_size)],
                dst=dequant_flat[:, nl.ds((1 - cfg.shard_id) * cfg.shard_size, cfg.shard_size)],
                pipe_id=0,
                name=inst_name("prequant_dequant_gather_sendrecv"),
            )

    # When output is packed in HBM, transpose and concatenate [quant | scales] -> [B*S, H + H/4] for A2A-v
    elif output_quant != None and cfg.is_output_quant_packed:
        n_BxS_tiles = div_ceil(cfg.shard_size, dims.pmax)
        H_packed = dims.num_H512_tiles * dims.H0
        # Compact-scale row [scale (H/32) | quant (H)]: only the 4 leading partitions of each 32-partition
        # quadrant of a quantize_mx scale tile hold scales (the ones nc_matmul_mx reads), so keep those
        # 16 of 128 per H512 tile: col h*16 + q*4 + r <- scale tile row q*32 + r of H512 tile h.
        _H_cs = dims.num_H512_tiles * _COMPACT_SCALES_PER_H512
        # quant columns kept: H, or hidden_actual when the padded quant tail is dropped (QUANT_AG_DROP_PAD; with the
        # per-quarter-tail H padding the pad of quant col h512*512 + p*4 + q is exactly the tail hidden_actual..H)
        _Hq = output_quant.shape[1] - _H_cs
        _scale_compact = output_quant.shape[1] in (dims.H + _H_cs, dims.hidden_actual + _H_cs)

        # Reinterpret f8x4 -> f32 for transpose, since PE does not allow transpose with f8x4
        output_quant_sb = output_quant_sb.view(nl.float32)
        output_quant_transposed_sb = nl.ndarray((dims.pmax, n_BxS_tiles, H_packed), dtype=nl.float32, buffer=nl.sbuf)
        _transpose_qmx_output(
            dims=dims, cfg=cfg, src_sb=output_quant_sb, dst_sb=output_quant_transposed_sb, name_tag="quant"
        )

        # Reinterpret f32 -> f8 (unpacks x4 to individual f8 elements), then spill quant data to [B*S, 0:H]
        output_quant_transposed_view = output_quant_transposed_sb.view(cfg.output_quant_dtype)
        _spill_tiled_sb_to_hbm(
            src_sb=output_quant_transposed_view[:, :, 0:_Hq]
            if (_scale_compact and _Hq < dims.H)
            else output_quant_transposed_view,
            dst_hbm=output_quant,
            shard_size=cfg.shard_size,
            BxS_offset=cfg.BxS_offset,
            total_free=_Hq if _scale_compact else dims.H,
            dst_free_offset=_H_cs if _scale_compact else 0,
        )

        # Reinterpret u8 -> f8 for transpose, since PE does not allow transpose with u8
        output_scale_sb = output_scale_sb.view(_UINT8_TP_VIEW_DTYPE)
        output_scale_transposed_sb = nl.ndarray(
            (dims.pmax, n_BxS_tiles, H_packed), dtype=_UINT8_TP_VIEW_DTYPE, buffer=nl.sbuf
        )
        _transpose_qmx_output(
            dims=dims, cfg=cfg, src_sb=output_scale_sb, dst_sb=output_scale_transposed_sb, name_tag="scale"
        )

        if _scale_compact:
            # Select rows q*32 + 0..3 of every H512 tile (cols h*128 + q*32 + r) into [tokens, H/32] with one
            # integer copy per token tile (uint8 view: an exact byte copy), then spill to [B*S, 0:H/32].
            _q_rows = _COMPACT_SCALES_PER_H512 // 4
            _q_step = dims.H0 // 4
            _scale_u8 = output_scale_transposed_sb.view(nl.uint8)
            _scale_cs_sb = nl.ndarray((dims.pmax, n_BxS_tiles, _H_cs), dtype=nl.uint8, buffer=nl.sbuf)
            for _b in range(n_BxS_tiles):
                _tok = min(dims.pmax, cfg.shard_size - _b * dims.pmax)
                nisa.tensor_copy(
                    dst=_scale_cs_sb[0:_tok, _b, :],
                    src=_scale_u8.ap(
                        pattern=[
                            [n_BxS_tiles * H_packed, _tok],
                            [dims.H0, dims.num_H512_tiles],
                            [_q_step, 4],
                            [1, _q_rows],
                        ],
                        offset=_b * H_packed,
                    ),
                    engine=freeze_engine(nisa.vector_engine),
                    name=inst_name(f"prequant_scale_compact_copy_b{_b}"),
                )
            _spill_tiled_sb_to_hbm(
                src_sb=_scale_cs_sb.view(cfg.output_quant_dtype),
                dst_hbm=output_quant,
                shard_size=cfg.shard_size,
                BxS_offset=cfg.BxS_offset,
                total_free=_H_cs,
                dst_free_offset=0,
            )
        else:
            # Reinterpret f8 -> f8 used by packed output_quant, then spill scales to [B*S, H:H+H/4]
            output_scale_transposed_sb = output_scale_transposed_sb.view(cfg.output_quant_dtype)
            _spill_tiled_sb_to_hbm(
                src_sb=output_scale_transposed_sb,
                dst_hbm=output_quant,
                shard_size=cfg.shard_size,
                BxS_offset=cfg.BxS_offset,
                total_free=H_packed,
                dst_free_offset=dims.H,
            )

    # When output is untransposed in HBM, gather output_quant and output_scale separately in HBM
    elif output_quant != None:
        nisa.dma_copy(
            src=output_quant_sb[0 : dims.H0, 0 : dims.num_H512_tiles, 0 : cfg.shard_size],
            dst=output_quant[0 : dims.H0, 0 : dims.num_H512_tiles, nl.ds(cfg.BxS_offset, cfg.shard_size)],
            name=dma_name(f"prequant_gather_quant_b{cfg.BxS_offset}"),
        )
        nisa.dma_copy(
            src=output_scale_sb[0 : dims.H0, 0 : dims.num_H512_tiles, 0 : cfg.shard_size],
            dst=output_scale[0 : dims.H0, 0 : dims.num_H512_tiles, nl.ds(cfg.BxS_offset, cfg.shard_size)],
            name=dma_name(f"prequant_gather_scale_b{cfg.BxS_offset}"),
        )

    # Step 6: Spill residual result to HBM
    if cfg.is_residual_add:
        residual_transposed_sb = _transpose_residual(dims=dims, cfg=cfg, residual_sb=residual_sb)
        _spill_tiled_sb_to_hbm(
            src_sb=residual_transposed_sb,
            dst_hbm=output_residual,
            shard_size=cfg.shard_size,
            BxS_offset=cfg.BxS_offset,
            total_free=dims.H,
        )

    # Return
    outputs = [output, output_quant]
    if not cfg.is_output_quant_packed:
        outputs.append(output_scale)
    if cfg.is_residual_add:
        outputs.append(residual)

    return outputs


def _transpose_rows_on_chip(dims, cfg, rows_sb, input_tile_sb):
    """[BxS, H] SBUF rows -> input_tile_sb [H0, BxS, H1] with h = j * H0 + p (the hidden_dim_tp layout).

    One nc_transpose per H0-wide column block j ([BxS, H0] -> [H0, BxS]) into a single PSUM tile laid out
    [H0, H1, BxS], then one PSUM -> SBUF copy through the (H1, BxS) -> (BxS, H1) permuted view. Pure data
    movement (PE transpose + copy), so the tile holds exactly the bytes the HBM dma_transpose would load.
    VLLM_NEURON_MEGA_PREQUANT_ONCHIP_COPY_ENGINE: engine for the copy (default vector).
    """
    BxS, H0, H1 = cfg.BxS_tile_size, dims.H0, dims.H1
    tp_psum = nl.ndarray((H0, H1 * BxS), dtype=rows_sb.dtype, buffer=nl.psum)
    for j in range(H1):
        nisa.nc_transpose(
            dst=tp_psum[:, j * BxS : (j + 1) * BxS],
            data=rows_sb[0:BxS, j * H0 : (j + 1) * H0],
            name=inst_name(f"prequant_onchip_xpose_j{j}"),
        )
    _eng = _os.environ.get("VLLM_NEURON_MEGA_PREQUANT_ONCHIP_COPY_ENGINE", "") or "vector"
    nisa.tensor_copy(
        dst=input_tile_sb,
        src=tp_psum.reshape((H0, H1, BxS)).permute(dims=[0, 2, 1]),
        engine=getattr(nisa, f"{_eng}_engine"),
        name=inst_name("prequant_onchip_xpose_copy"),
    )
    return input_tile_sb


def _load_hidden_compute_residual(
    dims,
    cfg,
    input_hbm_view,
    residual_hbm_view,
    input_tile_sb,
    residual_sb,
    hbm_tile_offset,
    tile_BxS_start_idx,
    residual_tile_BxS_slice,
):
    """Load input (+ optional residual) from HBM with DMA transpose and compute residual add."""
    input_src_view = (
        input_hbm_view.slice(dim=0, start=hbm_tile_offset, end=hbm_tile_offset + cfg.BxS_tile_size * dims.H1)
        .expand_dim(dim=1)
        .expand_dim(dim=1)
    )
    input_dst_view = input_tile_sb.flatten_dims(start_dim=1, end_dim=2).expand_dim(dim=1).expand_dim(dim=1)

    if cfg.is_residual_add:
        residual_src_view = (
            residual_hbm_view.slice(dim=0, start=hbm_tile_offset, end=hbm_tile_offset + cfg.BxS_tile_size * dims.H1)
            .expand_dim(dim=1)
            .expand_dim(dim=1)
        )
        residual_dst_view = (
            residual_sb.slice(dim=1, start=tile_BxS_start_idx, end=tile_BxS_start_idx + cfg.BxS_tile_size)
            .flatten_dims(start_dim=1, end_dim=2)
            .expand_dim(dim=1)
            .expand_dim(dim=1)
        )

        # Transpose load residual and input
        nisa.dma_transpose(
            dst=residual_dst_view,
            src=residual_src_view,
            name=dma_name(f"prequant_residual_load_t{tile_BxS_start_idx}"),
        )
        nisa.dma_transpose(
            dst=input_dst_view,
            src=input_src_view,
            name=dma_name(f"prequant_hidden_load_t{tile_BxS_start_idx}"),
        )

        # Residual add: hidden = input + residual
        nisa.tensor_tensor(
            residual_sb[:, residual_tile_BxS_slice, :],
            input_tile_sb,
            residual_sb[:, residual_tile_BxS_slice, :],
            nl.add,
            name=inst_name(f"prequant_residual_add_t{tile_BxS_start_idx}"),
        )
        hidden_sb = residual_sb[:, residual_tile_BxS_slice, :]
    else:
        # Transpose load input
        _hw = int(_os.environ.get("VLLM_NEURON_MEGA_PREQUANT_HIDDEN_HWDGE", "0") or "0")
        n_rows = cfg.BxS_tile_size * dims.H1
        if _hw and n_rows % 16 == 0 and dims.H0 <= 128 and input_tile_sb.dtype in (nl.bfloat16, nl.float16):
            # VLLM_NEURON_MEGA_PREQUANT_HIDDEN_HWDGE=1 (r15_queue): the same transpose as n_rows / 16 hardware-DGE
            # transposes of 16 source rows each (HWDGE transpose needs src.shape[0] == 16 rows, <= 128 columns,
            # 2-byte dtype) instead of one static-descriptor transpose (one 2-byte descriptor per element, which
            # crawls through the 16 DMA rings shared with the gate/up/down weight streams). Pure data movement.
            for c in range(n_rows // 16):
                nisa.dma_transpose(
                    dst=input_dst_view.slice(dim=3, start=c * 16, end=(c + 1) * 16),
                    src=input_src_view.slice(dim=0, start=c * 16, end=(c + 1) * 16),
                    dge_mode=nisa.dge_mode.hwdge,
                    name=dma_name(f"prequant_hidden_load_t{tile_BxS_start_idx}" + (f"_c{c}" if c else "")),
                )
        else:
            nisa.dma_transpose(
                dst=input_dst_view,
                src=input_src_view,
                name=dma_name(f"prequant_hidden_load_t{tile_BxS_start_idx}"),
            )
        hidden_sb = input_tile_sb

    return hidden_sb


def _compute_rmsnorm(
    dims,
    cfg,
    hidden_sb,
    input_tile_sb,
    output,
    gamma_sb,
    zero_bias,
    reduction_const_matrix,
    eps_loaded,
    output_tile_BxS_slice,
    tile_idx=None,
):
    """Compute RMSNorm on tile: output = (hidden * gamma) / RMS(hidden)."""

    # Allocations
    square = nl.ndarray((dims.H0, cfg.BxS_tile_size, dims.H1), dtype=dims.inter_dtype, buffer=nl.sbuf)
    reduced = nl.ndarray((dims.H0, cfg.BxS_tile_size), dtype=dims.inter_dtype, buffer=nl.sbuf)
    final_reduced = nl.ndarray((dims.H0, cfg.BxS_tile_size), dtype=nl.float32, buffer=nl.psum)
    sqrt = nl.ndarray((dims.H0, cfg.BxS_tile_size), dtype=dims.inter_dtype, buffer=nl.sbuf)

    # Input ^2
    nisa.activation(
        dst=square, op=nl.square, data=hidden_sb, bias=zero_bias, name=inst_name(f"prequant_rms_square_t{tile_idx}")
    )

    # Input * gamma (broadcast gamma across BxS_tile_size)
    gamma_sb_view = gamma_sb.expand_dim(dim=1).broadcast(dim=1, size=cfg.BxS_tile_size)
    nisa.tensor_tensor(
        input_tile_sb, hidden_sb, gamma_sb_view, nl.multiply, name=inst_name(f"prequant_gamma_mul_t{tile_idx}")
    )

    # Reduce squared input along H1 dimension (last free dimension)
    nisa.tensor_reduce(dst=reduced, op=nl.add, data=square, axis=2, name=inst_name(f"prequant_rms_reduce_t{tile_idx}"))

    # Complete reduction across H0 dimension using matmul
    nisa.nc_matmul(
        dst=final_reduced,
        stationary=reduction_const_matrix,
        moving=reduced,
        name=inst_name(f"prequant_rms_matmul_reduce_t{tile_idx}"),
    )

    # Compute 1/sqrt(mean(x^2) + eps)
    nisa.activation(
        dst=sqrt,
        op=nl.rsqrt,
        data=final_reduced,
        scale=(1.0 / dims.hidden_actual),
        bias=eps_loaded,
        name=inst_name(f"prequant_rms_rsqrt_t{tile_idx}"),
    )

    # Compute input * 1/RMS(input)
    sqrt_view = sqrt.expand_dim(dim=2).broadcast(dim=2, size=dims.H1)
    nisa.tensor_tensor(
        output[:, output_tile_BxS_slice, :],
        input_tile_sb,
        sqrt_view,
        nl.multiply,
        name=inst_name(f"prequant_norm_mul_t{tile_idx}"),
    )


def _swizzle_quantize_mx(
    dims,
    cfg,
    output,
    output_tile_swizzled,
    output_quant,
    output_quant_sb,
    output_scale,
    output_scale_sb,
    output_input_dequant_scale,
    output_tile_BxS_slice,
    quant_tile_BxS_slice,
    is_row_quant,
    output_row_dequant_scale,
    tile_BxS_offset,
):
    """Swizzle normalized output and quantize to MX format."""

    # Swizzle from [H0, BxS_tile_size, H1] to [H0, num_H512_tiles, BxS_tile_size, _q_width]
    if is_row_quant:
        # ROW_QUANT: quantize first, then swizzle the quantized data
        output_tile_fresh = nl.ndarray((dims.H0, cfg.BxS_tile_size, dims.H1), dtype=output.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=output_tile_fresh,
            src=output[0 : dims.H0, output_tile_BxS_slice, 0 : dims.H1],
            name=inst_name(f"prequant_row_fresh_copy_o{tile_BxS_offset}"),
        )
        quantized_tile_bf16, tile_dequant_scale = row_quantization(output_tile_fresh)
        nisa.tensor_copy(
            dst=output_row_dequant_scale[0 : dims.H0, tile_BxS_offset : tile_BxS_offset + cfg.BxS_tile_size, 0:1],
            src=tile_dequant_scale,
            name=inst_name(f"prequant_row_dequant_copy_o{tile_BxS_offset}"),
        )
        for h512_tile_idx in nl.affine_range(dims.num_H512_tiles):
            for q_idx in nl.affine_range(_q_width):
                nisa.tensor_copy(
                    dst=output_tile_swizzled[0 : dims.H0, h512_tile_idx, 0 : cfg.BxS_tile_size, q_idx],
                    src=quantized_tile_bf16[
                        0 : dims.H0, 0 : cfg.BxS_tile_size, q_idx * dims.num_H512_tiles + h512_tile_idx
                    ],
                    name=inst_name(f"prequant_row_swizzle_copy_o{tile_BxS_offset}_h{h512_tile_idx}_q{q_idx}"),
                )
    else:
        # STATIC_MX / HW_MX: swizzle directly from normalized output
        if _os.environ.get("VLLM_NEURON_MEGA_ROUTER_FUSE") == "1":
            # One strided copy instead of num_H512_tiles * q_width tiny copies: H1 index = q * num_H512 + h,
            # so view the source as [H0, BxS, q, h] and permute to the swizzled [H0, h, BxS, q] layout.
            src_view = (
                output[0 : dims.H0, output_tile_BxS_slice, 0 : dims.H1]
                .reshape_dim(dim=2, shape=[_q_width, dims.num_H512_tiles])
                .permute(dims=[0, 3, 1, 2])
            )
            nisa.tensor_copy(
                dst=output_tile_swizzled[0 : dims.H0, 0 : dims.num_H512_tiles, 0 : cfg.BxS_tile_size, 0:_q_width],
                src=src_view,
                engine=freeze_engine(nisa.vector_engine),
                name=inst_name(f"prequant_swizzle_copy_o{tile_BxS_offset}_fused"),
            )
        else:
            for h512_tile_idx in nl.affine_range(dims.num_H512_tiles):
                for q_idx in nl.affine_range(_q_width):
                    nisa.tensor_copy(
                        dst=output_tile_swizzled[0 : dims.H0, h512_tile_idx, 0 : cfg.BxS_tile_size, q_idx],
                        src=output[0 : dims.H0, output_tile_BxS_slice, q_idx * dims.num_H512_tiles + h512_tile_idx],
                        name=inst_name(f"prequant_swizzle_copy_o{tile_BxS_offset}_h{h512_tile_idx}_q{q_idx}"),
                    )

    # Quantize
    if is_row_quant:
        # ROW_QUANT: cast swizzled bf16 → fp8 → fp8_x4, dummy 127 MX scales
        total_free = dims.num_H512_tiles * cfg.BxS_tile_size * _q_width
        swizzled_flat = output_tile_swizzled.reshape((dims.H0, total_free))
        quantized_fp8 = nl.ndarray(swizzled_flat.shape, dtype=nl.float8_e4m3fn, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=quantized_fp8, src=swizzled_flat, name=inst_name(f"prequant_row_fp8_copy_o{tile_BxS_offset}")
        )
        total_x4 = dims.num_H512_tiles * cfg.BxS_tile_size
        temp_quant = nl.ndarray((dims.H0, total_x4), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=temp_quant.view(nl.uint32),
            src=quantized_fp8.view(nl.uint32),
            engine=nisa.vector_engine,
            name=inst_name(f"prequant_row_pack_copy_o{tile_BxS_offset}"),
        )
        temp_quant_3d = temp_quant.reshape((dims.H0, dims.num_H512_tiles, cfg.BxS_tile_size))
        for h512_tile_idx in nl.sequential_range(dims.num_H512_tiles):
            nisa.tensor_copy(
                dst=output_quant[0 : dims.H0, h512_tile_idx : h512_tile_idx + 1, quant_tile_BxS_slice],
                src=temp_quant_3d[:, h512_tile_idx : h512_tile_idx + 1, :],
                name=inst_name(f"prequant_row_quant_store_o{tile_BxS_offset}_h{h512_tile_idx}"),
            )
            nisa.memset(
                dst=output_scale[0 : dims.H0, h512_tile_idx : h512_tile_idx + 1, quant_tile_BxS_slice],
                value=127,
                name=inst_name(f"prequant_row_scale_memset_o{tile_BxS_offset}_h{h512_tile_idx}"),
            )
    elif cfg.is_static_mx:
        # STATIC_MX: software static quantization + dummy 127 MX scales
        total_free = dims.num_H512_tiles * cfg.BxS_tile_size * _q_width
        swizzled_flat = output_tile_swizzled.reshape((dims.H0, total_free))
        quantized_flat, _ = static_quantization(swizzled_flat, output_input_dequant_scale)
        # Cast bf16 → fp8, then reinterpret as fp8_x4
        quantized_fp8 = nl.ndarray(quantized_flat.shape, dtype=nl.float8_e4m3fn, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=quantized_fp8, src=quantized_flat, name=inst_name(f"prequant_static_fp8_copy_o{tile_BxS_offset}")
        )
        total_x4 = dims.num_H512_tiles * cfg.BxS_tile_size
        temp_quant = nl.ndarray((dims.H0, total_x4), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=temp_quant.view(nl.uint32),
            src=quantized_fp8.view(nl.uint32),
            engine=nisa.vector_engine,
            name=inst_name(f"prequant_static_pack_copy_o{tile_BxS_offset}"),
        )
        # Copy to output per H512 tile
        temp_quant_3d = temp_quant.reshape((dims.H0, dims.num_H512_tiles, cfg.BxS_tile_size))
        for h512_tile_idx in nl.sequential_range(dims.num_H512_tiles):
            nisa.tensor_copy(
                dst=output_quant[0 : dims.H0, h512_tile_idx : h512_tile_idx + 1, quant_tile_BxS_slice],
                src=temp_quant_3d[:, h512_tile_idx : h512_tile_idx + 1, :],
                name=inst_name(f"prequant_static_quant_store_o{tile_BxS_offset}_h{h512_tile_idx}"),
            )
            nisa.memset(
                dst=output_scale[0 : dims.H0, h512_tile_idx : h512_tile_idx + 1, quant_tile_BxS_slice],
                value=127,
                name=inst_name(f"prequant_static_scale_memset_o{tile_BxS_offset}_h{h512_tile_idx}"),
            )
    else:
        # Hardware MX quantization
        # NOTE: since QMX cannot have strided output AP, QMX is called on each contiguous region of swizzled tile
        for h512_tile_idx in nl.sequential_range(dims.num_H512_tiles):
            nisa.quantize_mx(
                src=output_tile_swizzled[
                    0 : dims.H0, h512_tile_idx : h512_tile_idx + 1, 0 : cfg.BxS_tile_size, 0:_q_width
                ],
                dst=output_quant_sb[0 : dims.H0, h512_tile_idx : h512_tile_idx + 1, quant_tile_BxS_slice],
                dst_scale=output_scale_sb[0 : dims.H0, h512_tile_idx : h512_tile_idx + 1, quant_tile_BxS_slice],
                name=inst_name(f"prequant_quantize_mx_o{tile_BxS_offset}_h{h512_tile_idx}"),
            )


def _transpose_qmx_output(dims, cfg, src_sb, dst_sb, name_tag=None):
    """Transpose from [H0, num_H512_tiles, shard_size] to [pmax, shard_size/pmax, num_H512_tiles * H0].

    Determines PSUM sizing and strided transpose based on src dtype:
    - 4-byte types (f32): non-strided PSUM, tile_H = psum_fmax
    - 1-byte types (f8): strided PSUM with _1B_XPOSE_PSUM_STEP, tile_H = psum_fmax * 2
    """

    # Tiling strategy
    n_BxS_tiles = div_ceil(cfg.shard_size, dims.pmax)
    src_dtype = src_sb.dtype
    is_1byte = src_dtype == _UINT8_TP_VIEW_DTYPE
    transpose_tile_H = dims.psum_fmax * 2 if is_1byte else dims.psum_fmax
    num_H_tiles_per_psum = transpose_tile_H // dims.H0
    num_H_tile_groups = div_ceil(dims.num_H512_tiles, num_H_tiles_per_psum)

    # Transpose loop
    for bxs_tile_idx in nl.affine_range(n_BxS_tiles):
        tile_tokens = min(dims.pmax, cfg.shard_size - bxs_tile_idx * dims.pmax)
        bxs_start = bxs_tile_idx * dims.pmax
        for H_group_idx in nl.affine_range(num_H_tile_groups):
            H_tiles_in_group = min(num_H_tiles_per_psum, dims.num_H512_tiles - H_group_idx * num_H_tiles_per_psum)
            psum_tile_H = H_tiles_in_group * dims.H0
            psum_shape = (
                (dims.pmax, transpose_tile_H, _1B_XPOSE_PSUM_STEP) if is_1byte else (dims.pmax, transpose_tile_H)
            )
            transposed_psum = nl.ndarray(psum_shape, dtype=src_dtype, buffer=nl.psum)
            for H_tile_grp_idx in nl.affine_range(H_tiles_in_group):
                H_tile_idx = H_group_idx * num_H_tiles_per_psum + H_tile_grp_idx
                dst_tile = (
                    transposed_psum[0:tile_tokens, nl.ds(H_tile_grp_idx * dims.H0, dims.H0), 0]
                    if is_1byte
                    else transposed_psum[0:tile_tokens, nl.ds(H_tile_grp_idx * dims.H0, dims.H0)]
                )
                nisa.nc_transpose(
                    data=src_sb[0 : dims.H0, H_tile_idx, nl.ds(bxs_start, tile_tokens)],
                    dst=dst_tile,
                    name=inst_name(f"prequant_{name_tag}_xpose_b{bxs_tile_idx}_g{H_group_idx}_t{H_tile_grp_idx}"),
                )
            dst_H_offset = H_group_idx * num_H_tiles_per_psum * dims.H0
            src_tile = (
                transposed_psum[0:tile_tokens, 0:psum_tile_H, 0]
                if is_1byte
                else transposed_psum[0:tile_tokens, 0:psum_tile_H]
            )
            # PREQUANT_XPOSE_COPY_ENGINE=act: all PSUM->SBUF copies on Scalar, keeping Vector free for the
            # router chain that runs concurrently (default alternates Vector/Scalar by H-group).
            copy_on_act = _os.environ.get("VLLM_NEURON_MEGA_PREQUANT_XPOSE_COPY_ENGINE") == "act"
            nisa.tensor_copy(
                dst=dst_sb[0:tile_tokens, bxs_tile_idx, nl.ds(dst_H_offset, psum_tile_H)],
                src=src_tile,
                engine=nisa.vector_engine if H_group_idx % 2 == 0 and not copy_on_act else nisa.scalar_engine,
                name=inst_name(f"prequant_{name_tag}_xpose_copy_b{bxs_tile_idx}_g{H_group_idx}"),
            )


def _transpose_residual(dims, cfg, residual_sb):
    """
    PE transpose residual_sb from [H0, shard_size, H1] to [pmax, num_pmax_token_tiles, H].

    residual_sb actual layout: (H0, shard_size * H1)
    To access [0:H0, pmax_token_tile_idx*pmax : pmax_token_tile_idx*pmax+tile_tokens_actual, H1_idx]
    as (H0, tile_tokens_actual): element [p, t, h1] is at position p * (shard_size * H1) + t * H1 + h1
    AP: [[shard_size*H1, H0], [H1, tile_tokens_actual]], offset = pmax_token_tile_idx * pmax * H1 + H1_idx
    """

    # Tiling strategy
    num_pmax_token_tiles = div_ceil(cfg.shard_size, dims.pmax)
    residual_dtype = residual_sb.dtype
    is_16bit = residual_dtype in [nl.float16, nl.bfloat16]
    transpose_tile_H = dims.psum_fmax * 2 if is_16bit else dims.psum_fmax
    num_transpose_tiles = dims.num_H512_tiles // 2 if is_16bit else dims.num_H512_tiles
    num_H1_per_transpose_tile = transpose_tile_H // dims.H0

    residual_transposed_sb = nl.ndarray((dims.pmax, num_pmax_token_tiles, dims.H), dtype=residual_dtype, buffer=nl.sbuf)
    for pmax_token_tile_idx in nl.affine_range(num_pmax_token_tiles):
        tile_tokens_actual = min(dims.pmax, cfg.shard_size - pmax_token_tile_idx * dims.pmax)
        for transpose_tile_idx in nl.affine_range(num_transpose_tiles):
            residual_transposed_tile_psum = nl.ndarray(
                (dims.pmax, transpose_tile_H), dtype=residual_dtype, buffer=nl.psum
            )
            for h1_in_tile_idx in nl.affine_range(num_H1_per_transpose_tile):
                H1_idx = transpose_tile_idx * num_H1_per_transpose_tile + h1_in_tile_idx
                nisa.nc_transpose(
                    dst=residual_transposed_tile_psum[0:tile_tokens_actual, nl.ds(h1_in_tile_idx * dims.H0, dims.H0)],
                    data=residual_sb[
                        :,
                        pmax_token_tile_idx * dims.pmax : pmax_token_tile_idx * dims.pmax + tile_tokens_actual,
                        H1_idx,
                    ],
                    name=inst_name(
                        f"prequant_resid_xpose_p{pmax_token_tile_idx}_t{transpose_tile_idx}_h{h1_in_tile_idx}"
                    ),
                )
            nisa.tensor_copy(
                dst=residual_transposed_sb[
                    0:tile_tokens_actual,
                    pmax_token_tile_idx,
                    nl.ds(transpose_tile_idx * transpose_tile_H, transpose_tile_H),
                ],
                src=residual_transposed_tile_psum[0:tile_tokens_actual, 0:transpose_tile_H],
                engine=nisa.vector_engine if transpose_tile_idx % 2 == 0 else nisa.scalar_engine,
                name=inst_name(f"prequant_resid_xpose_copy_p{pmax_token_tile_idx}_t{transpose_tile_idx}"),
            )

    return residual_transposed_sb


def _spill_tiled_sb_to_hbm(src_sb, dst_hbm, shard_size, BxS_offset, total_free, dst_free_offset=0):
    """DMA spill from tiled SBUF [pmax, n_tiles, total_free] to a region of HBM [..., dst_total_free].

    Args:
        src_sb: Source SBUF tensor or NkiTensor of shape [pmax, n_tiles, total_free].
        dst_hbm: Destination HBM tensor or NkiTensor.
        shard_size: Total number of token rows to spill.
        BxS_offset: Row offset in dst_hbm.
        total_free: Number of elements in the free dimension per tile.
        dst_free_offset: Starting offset along the free (last) dimension of dst_hbm.
    """
    pmax = nl.tile_size.pmax
    num_full_tiles = shard_size // pmax
    remainder = shard_size % pmax
    src_view = src_sb
    dst_view = dst_hbm
    dst_total_free = dst_view.shape[-1]

    if remainder == 0 and num_full_tiles > 1:
        # All tiles are full and multiple tiles - one vectorized DMA.
        # Reshape dst region [N*pmax, total_free] -> [N, pmax, total_free] -> [pmax, N, total_free]
        src_3d = src_view.slice(dim=1, start=0, end=num_full_tiles)
        dst_tile = (
            dst_view.slice(dim=0, start=BxS_offset, end=BxS_offset + shard_size)
            .slice(dim=1, start=dst_free_offset, end=dst_free_offset + total_free)
            .reshape_dim(dim=0, shape=(num_full_tiles, pmax))
            .permute((1, 0, 2))
        )
        nisa.dma_copy(
            src=src_3d,
            dst=dst_tile,
            name=dma_name(f"prequant_spill_full_f{dst_free_offset}_b{BxS_offset}"),
        )
    elif remainder == 0:
        # Single full tile
        src_tile = src_view.select(dim=1, index=0)
        dst_tile = dst_view.slice(dim=0, start=BxS_offset, end=BxS_offset + pmax).slice(
            dim=1, start=dst_free_offset, end=dst_free_offset + total_free
        )
        nisa.dma_copy(
            src=src_tile,
            dst=dst_tile,
            name=dma_name(f"prequant_spill_single_f{dst_free_offset}_b{BxS_offset}"),
        )
    else:
        # Has partial last tile
        if num_full_tiles > 1:
            # Vectorized DMA for full tiles
            src_3d = src_view.slice(dim=1, start=0, end=num_full_tiles)
            full_size = num_full_tiles * pmax
            dst_tile = (
                dst_view.slice(dim=0, start=BxS_offset, end=BxS_offset + full_size)
                .slice(dim=1, start=dst_free_offset, end=dst_free_offset + total_free)
                .reshape_dim(dim=0, shape=(num_full_tiles, pmax))
                .permute((1, 0, 2))
            )
            nisa.dma_copy(
                src=src_3d,
                dst=dst_tile,
                name=dma_name(f"prequant_spill_full_f{dst_free_offset}_b{BxS_offset}"),
            )
        elif num_full_tiles == 1:
            # Single full tile
            src_tile = src_view.select(dim=1, index=0)
            dst_tile = dst_view.slice(dim=0, start=BxS_offset, end=BxS_offset + pmax).slice(
                dim=1, start=dst_free_offset, end=dst_free_offset + total_free
            )
            nisa.dma_copy(
                src=src_tile,
                dst=dst_tile,
                name=dma_name(f"prequant_spill_single_f{dst_free_offset}_b{BxS_offset}"),
            )
        # Single DMA for partial last tile
        partial_offset = num_full_tiles * pmax
        src_partial = src_view.slice(dim=0, start=0, end=remainder).select(dim=1, index=num_full_tiles)
        dst_partial = dst_view.slice(
            dim=0, start=BxS_offset + partial_offset, end=BxS_offset + partial_offset + remainder
        ).slice(dim=1, start=dst_free_offset, end=dst_free_offset + total_free)
        nisa.dma_copy(
            src=src_partial,
            dst=dst_partial,
            # b4's post_sched put the scale-part spill (f0) on SP and the quant-part spill on ACT
            engine=freeze_engine(nisa.engine.sync if dst_free_offset == 0 else nisa.engine.scalar),
            dge_mode=freeze_dge_mode(nisa.dge_mode.hwdge),
            name=dma_name(f"prequant_spill_partial_f{dst_free_offset}_b{BxS_offset}"),
        )
