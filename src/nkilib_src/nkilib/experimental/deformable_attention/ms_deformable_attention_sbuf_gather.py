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

"""Multi-scale deformable attention forward on trn3 that keeps every level of a batch in SBUF and gathers the
bilinear corners from it with tensor indirection."""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.allocator import sizeinbytes
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import (
    div_ceil,
    get_ceil_aligned_size,
    get_verified_program_sharding_info,
    resolve_dtype_to_nki,
)
from .ms_deformable_attention_quad import _floor

_P_MAX = nl.tile_size.pmax
_GROUP = 16  # partitions per tensor-indirection group: the 16 channel pairs of one head share its offsets
_HEADS = 8  # one head per group: 8 groups of 16 channel pairs fill the 128 partitions
_HEAD_CHANNELS = 32  # 16 pairs of bfloat16 channels, packed as one 32-bit pixel per partition
_POINTS = (1, 2, 4, 8)  # 4 corners x N_p x queries per row = 32 gather entries per head and query row
_ENTRIES = 2 * _GROUP  # gather entries per head and query row: two index columns of 16
_BLEND_ROWS = 32  # query rows per blend pass, the size of the products buffer
_MAX_LEVEL_WIDTH = 512  # the relayout transposes up to 512 pixels (one PSUM bank of bfloat16) per step
_MAX_PLANE_ELEMENTS = 1 << 16  # tensor-indirection offsets are uint16
# A plane is the level padded with zeros: 2 rows above and below, 2 columns left and 1 right, and 1 spare pixel.
# Coordinates are clamped to [-1.5, size + 0.5], so a sample past a level's edge has both corners in the padding
# (column W + 3 of a row is column 0 of the next, the spare pixel the last row's). A block of NaN pixels follows, which
# the corners of a sample with a NaN or infinite location read: its head's output is NaN, as the reference's is.
_PAD_BEFORE = 2  # rows above, columns left
_PAD_ROWS = 4  # rows above and below
_PAD_COLUMNS = 3  # columns left and right
_PAD_SPARE = 1
_NAN_PAIR = 0x7FC07FC0  # two bfloat16 quiet NaNs in one 32-bit pixel
_CLAMP = 1.5  # coordinates past -1.5 or size + 0.5 read only padding
_MEMSET_ELEMENTS = 8192  # padding zeroing chunk: memsets spanning over 64 KiB per partition left their end unset
_ALIGN = 64  # bytes: start of every SBUF buffer
_TRN3_SBUF_BYTES = 245752  # nl.tile_size.total_available_sbuf_size on trn3: the plan's budget outside a kernel
_COORD_DTYPES = ("bfloat16", "float16", "float32")  # locations and attention weights
# PSUM tiles, at fixed byte offsets so their reuse follows the tile objects: two weight-copy tiles, the index/weight
# transposes, the output transposes and the relayout transposes (14 KiB of the 16 KiB per partition).
_PSUM_WEIGHTS = (0, 4096)
_PSUM_COORDS = 8192
_PSUM_OUTPUT = 10240
_PSUM_RELAYOUT = 12288


@nki.jit
def ms_deformable_attention_sbuf_gather(
    value: nl.NkiTensor,
    spatial_shapes: tuple,
    level_start_index: tuple,
    sampling_locations: nl.NkiTensor,
    attention_weights: nl.NkiTensor,
    value_layout: str = "BLNC",
    sampling_locations_layout: str = "BQHLP2",
    align_corners: bool = False,
    padding_mode: str = "zeros",
) -> nl.NkiTensor:
    """
    Multi-scale deformable attention forward on trn3 for 8 heads of 32 bfloat16 channels, 1, 2, 4 or 8 points per
    level, and levels up to 512 pixels wide whose zero-padded planes together fit SBUF (one 200 x 200 level fits from
    2 points; see sbuf_gather_supported).

    For each batch, every level is copied once into SBUF as a zero-padded plane per (head, channel pair). For each tile
    of 128 query rows and each level, the Vector Engine computes the corners' offsets and their bilinear x attention
    weights; one tensor-indirection copy gathers every corner of the tile from the plane; the Tensor Engine copies each
    head's weights onto that head's 16 partitions; and the Vector Engine multiplies and sums them per query. No sample
    is read from HBM.

    Dimensions:
        B: Batch size
        N_q: Number of queries
        N_h: Number of attention heads (8)
        C_h: Channels per head (32)
        N_l: Number of feature pyramid levels
        N_p: Number of sampling points per query per head per level (1, 2, 4 or 8)
        L: Total flattened spatial dimension (sum of H_i * W_i across all levels)

    Args:
        value (nl.NkiTensor): [B, L, N_h, C_h] bfloat16 value tensor in HBM ("BLNC")
        spatial_shapes (tuple): (H_i, W_i) of each level, W_i <= 512
        level_start_index (tuple): First row of each level in L
        sampling_locations (nl.NkiTensor): [B, N_q, N_h, N_l, N_p, 2] normalized (x, y) in HBM ("BQHLP2"), bfloat16,
            float16 or float32
        attention_weights (nl.NkiTensor): [B, N_q, N_h, N_l, N_p] in HBM, bfloat16, float16 or float32
        value_layout (str): "BLNC" only
        sampling_locations_layout (str): "BQHLP2" only
        align_corners (bool): False only: x maps [0, 1] to [-0.5, W - 0.5]
        padding_mode (str): "zeros" only: corners outside the level read zeros

    Returns:
        output (nl.NkiTensor): [B, N_q, N_h * C_h] bfloat16 attention output in HBM

    Notes:
        - Other calls are rejected while tracing, with the reason (sbuf_gather_supported gives the same answer on the
          host).
        - LNC=2 splits the batches between the programs when B is a multiple of 2, else the query tiles.
        - The corners are gathered as 32-bit words holding two bfloat16 channels, by the Vector Engine, which copies
          the bits unchanged (non-finite values included).
        - The bilinear x attention weights are rounded to bfloat16; the products and sums are float32.
        - Samples outside a level read only zero padding, whatever the level's edge holds. A NaN or infinite location
          gives NaN in its head's output only, as the reference does.
        - It needs NeuronCore-v4 (trn3) tensor indirection. It is validated on trn3 hardware; on trn3 A0 (trn3pre) it
          compiles but is not validated on silicon.

    Pseudocode:
        for b in batches of this program:
            plane[l][16 h + c, (y + 2) * (W_l + 3) + x + 2] = value[b, start_l + y * W_l + x, h, 2c : 2c + 2]
            for query tile t, level l:
                x = loc_x * W_l - 0.5, y = loc_y * H_l - 0.5, clamped to [-1.5, W_l + 0.5] x [-1.5, H_l + 0.5]
                (a NaN or infinite location: every corner reads NaN instead)
                for corners (x0 + e, y0 + r), e, r in {0, 1}:
                    offset = (y0 + 2 + r) * (W_l + 3) + x0 + 2 + e     # the padding reads zeros
                    weight = (1 - |x - x0 - e|) * (1 - |y - y0 - r|) * attention_weight
                acc[t] += sum over points and corners of weight * plane[l][offset]
            output[b, t] = acc[t]
    """
    _, n_programs, program_id = get_verified_program_sharding_info("ms_deformable_attention_sbuf_gather", (0, 1))
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen4,
        "ms_deformable_attention_sbuf_gather supports trn3 only: it gathers with tensor indirection",
    )
    kernel_assert(
        value_layout == "BLNC" and sampling_locations_layout == "BQHLP2",
        f"ms_deformable_attention_sbuf_gather: BLNC values and BQHLP2 locations only, got {value_layout} and "
        f"{sampling_locations_layout}",
    )
    B, L, N_h, C_h = value.shape
    _, N_q, _, N_l, N_p = attention_weights.shape
    kernel_assert(
        tuple(sampling_locations.shape) == (B, N_q, N_h, N_l, N_p, 2)
        and tuple(attention_weights.shape)[0:3] == (B, N_q, N_h),
        f"ms_deformable_attention_sbuf_gather: sampling_locations {tuple(sampling_locations.shape)} and "
        f"attention_weights {tuple(attention_weights.shape)} must be (B, N_q, N_h, N_l, N_p, 2) and "
        f"(B, N_q, N_h, N_l, N_p) for value {tuple(value.shape)} in BLNC and BQHLP2",
    )
    shapes, sb_plan, reason = _support(
        N_h, C_h, N_p, spatial_shapes, str(value.dtype), str(sampling_locations.dtype), str(attention_weights.dtype),
        value_layout, sampling_locations_layout, align_corners, padding_mode, nl.tile_size.total_available_sbuf_size,
    )  # fmt: skip
    kernel_assert(
        len(shapes) == N_l and len(level_start_index) == N_l,
        f"ms_deformable_attention_sbuf_gather: {len(shapes)} spatial shapes and {len(level_start_index)} level starts "
        f"for N_l={N_l} levels",
    )
    for level, (H, W) in enumerate(shapes):
        kernel_assert(
            0 <= level_start_index[level] and level_start_index[level] + H * W <= L,
            f"ms_deformable_attention_sbuf_gather: level {level} ({H} x {W} from row {level_start_index[level]}) is "
            f"outside the value's L={L} rows",
        )
    kernel_assert(reason is None, f"ms_deformable_attention_sbuf_gather: {reason}")

    E = N_h * C_h
    queries_per_row = _GROUP // (2 * N_p)
    queries_per_tile = _P_MAX * queries_per_row
    entries_per_query = 4 * N_p  # (x offset, point, row offset)
    K = N_h * N_l * N_p
    n_query_tiles = div_ceil(N_q, queries_per_tile)
    if B % n_programs == 0:
        batches = list(range(program_id * (B // n_programs), (program_id + 1) * (B // n_programs)))
        query_tiles = list(range(n_query_tiles))
    else:
        batches = list(range(B))
        query_tiles = [tile for tile in range(n_query_tiles) if tile % n_programs == program_id]

    output = nl.ndarray((B, N_q, E), dtype=value.dtype, buffer=nl.shared_hbm)
    loc_rows = sampling_locations.reshape((B * N_q, 2 * K))
    aw_rows = attention_weights.reshape((B * N_q, K))
    out_rows = output.reshape((B * N_q, E))
    value_rows = value.reshape((B * L, E))
    if len(query_tiles) == 0:
        return output  # this program has no work: the other program's query tiles cover N_q

    # ---- SBUF: the planes at the top, the work buffers from 0 (both from sb_plan; see _sb_plan)
    planes = []
    for level in range(N_l):
        plane = nl.ndarray(
            (_P_MAX, sb_plan.plane_elements[level]),
            dtype=nl.uint32,
            buffer=nl.sbuf,
            address=(0, sb_plan.plane_addresses[level]),
        )
        _zero_padding(plane, *shapes[level])
        planes.append(plane)
    buffers = {}
    for spec in sb_plan.buffers:
        buffers[spec.name] = [
            nl.ndarray(
                (_P_MAX,) + spec.free_shape,
                dtype=resolve_dtype_to_nki(spec.dtype),
                buffer=nl.sbuf,
                address=(0, spec.address + copy * spec.copy_bytes),
            )
            for copy in range(spec.copies)
        ]
    loc_tiles, aw_tiles = buffers["locations"], buffers["weights"]
    xy, floors, floor_tmp = buffers["xy"][0], buffers["floors"][0], buffers["floor_tmp"][0]
    nan_terms, not_nan, finite = buffers["nan_terms"][0], buffers["not_nan"][0], buffers["finite"][0]
    fractions, y_weights = buffers["fractions"][0], buffers["y_weights"][0]
    attention, row_base, corner_base = buffers["attention"][0], buffers["row_base"][0], buffers["corner_base"][0]
    corner_weights, corner_offsets = buffers["corner_weights"], buffers["corner_offsets"]
    offsets, head_weights, head_weights_bf16 = (
        buffers["offsets"],
        buffers["head_weights"][0],
        buffers["head_weights_bf16"],
    )
    gathered, expanded = buffers["gathered"][0], buffers["expanded"]
    products, partial_sums, accumulators = buffers["products"][0], buffers["partial_sums"], buffers["accumulators"]
    out_tiles, stage_tiles = buffers["out_tiles"], buffers["relayout_stage"]
    identity_bf16, identity_f32 = buffers["identity_bf16"][0], buffers["identity_f32"][0]
    for stage in stage_tiles:
        nisa.memset(dst=stage, value=0.0)  # a short relayout step transposes rows past its pixels
    nl.shared_identity_matrix(_P_MAX, dtype=nl.bfloat16, dst=identity_bf16)
    nl.shared_identity_matrix(_P_MAX, dtype=nl.float32, dst=identity_f32)
    # select[:, k][(h', k'), (h, c)] = (h' == h and k' == k): copies entry k of each head to its 16 partitions
    select = buffers["select"][0]
    nisa.memset(dst=select, value=0.0)
    for entry in range(_GROUP):  # one call per entry: affine_select takes at most 2 free dimensions on trn3 A0
        view = select[:, entry].reshape_dim(1, (N_h, _GROUP))
        nisa.affine_select(
            dst=view,
            pattern=[[_GROUP, N_h], [0, _GROUP]],  # 16 h + entry - (16 h' + k') == 0
            offset=entry,
            channel_multiplier=-1,
            on_true_tile=view,
            on_false_value=1.0,
            cmp_op=nl.not_equal,
        )
    psum_weights = [
        nl.ndarray((_P_MAX, 4, 2 * _P_MAX), dtype=nl.float32, buffer=nl.psum, address=(0, address))
        for address in _PSUM_WEIGHTS
    ]
    psum_coords = nl.ndarray((_P_MAX, 4, _P_MAX), dtype=nl.float32, buffer=nl.psum, address=(0, _PSUM_COORDS))
    psum_output = nl.ndarray((_P_MAX, 2, _P_MAX), dtype=nl.float32, buffer=nl.psum, address=(0, _PSUM_OUTPUT))
    psum_relayout = nl.ndarray(
        (_P_MAX, 2, _MAX_LEVEL_WIDTH), dtype=value.dtype, buffer=nl.psum, address=(0, _PSUM_RELAYOUT)
    )
    n_relayout_steps = [0]

    def transpose(dst, data):
        """PE transpose of data [r, n] into dst [n, r]. accumulate=False: each transpose overwrites its PSUM."""
        rows = data.shape[0]
        identity = identity_f32 if data.dtype == nl.float32 else identity_bf16
        nisa.nc_matmul(dst=dst, stationary=data, moving=identity[0:rows, 0:rows], is_transpose=True, accumulate=False)

    def relayout(batch):
        """Every level of batch into the planes: HBM rows of up to 512 pixels, two PE transposes per 128 pixels
        (even and odd channels), and one Scalar Engine copy packing each channel pair into the plane's interior."""
        for level in range(N_l):
            H, W = shapes[level]
            padded = (H + _PAD_ROWS) * (W + _PAD_COLUMNS)
            interior = (
                planes[level][:, 0:padded].view(nl.bfloat16).reshape((_P_MAX, H + _PAD_ROWS, W + _PAD_COLUMNS, 2))
            )
            image_rows = max(1, _MAX_LEVEL_WIDTH // W)
            for y0 in range(0, H, image_rows):
                rows = min(image_rows, H - y0)
                n_pixels = rows * W
                stage = stage_tiles[n_relayout_steps[0] % 2]
                n_relayout_steps[0] = n_relayout_steps[0] + 1
                full_blocks, remainder = divmod(n_pixels, _P_MAX)
                src0 = batch * L + level_start_index[level] + y0 * W
                if full_blocks > 0:
                    nisa.dma_copy(
                        dst=stage[:, 0:full_blocks, :],
                        src=value_rows[src0 : src0 + full_blocks * _P_MAX, :]
                        .reshape_dim(0, (full_blocks, _P_MAX))
                        .permute((1, 0, 2)),
                        dge_mode=nisa.dge_mode.hwdge,
                    )
                if remainder > 0:
                    nisa.dma_copy(
                        dst=stage[0:remainder, full_blocks, :],
                        src=value_rows[src0 + full_blocks * _P_MAX : src0 + n_pixels, :],
                        dge_mode=nisa.dge_mode.hwdge,
                    )
                # Whole 128-pixel blocks: neuronx-cc rejects a transpose of very few rows (a 1 x 1 level); the
                # pixels past n_pixels are never copied out of PSUM.
                for block in range(div_ceil(n_pixels, _P_MAX)):
                    pairs = stage[:, block].reshape((_P_MAX, _P_MAX, 2))
                    for half in range(2):
                        transpose(psum_relayout[:, half, block * _P_MAX : (block + 1) * _P_MAX], pairs[:, :, half])
                nisa.activation(
                    dst=interior[:, _PAD_BEFORE + y0 : _PAD_BEFORE + y0 + rows, _PAD_BEFORE : _PAD_BEFORE + W, :],
                    op=nl.copy,
                    data=psum_relayout[:, :, 0:n_pixels].reshape_dim(2, (rows, W)).permute((0, 2, 3, 1)),
                )

    def load_queries(slot, batch, tile):
        """Locations and weights of query tile `tile` of batch into slot: queries_per_row queries per partition."""
        q0 = tile * queries_per_tile
        n_queries = min(queries_per_tile, N_q - q0)
        full_rows, remainder = divmod(n_queries, queries_per_row)
        loc_tile, aw_tile = loc_tiles[slot], aw_tiles[slot]
        if n_queries < queries_per_tile:
            nisa.memset(dst=loc_tile, value=0.0)  # the missing queries get zero weights
            nisa.memset(dst=aw_tile, value=0.0)
        r0 = batch * N_q + q0
        if full_rows > 0:
            rows = slice(r0, r0 + full_rows * queries_per_row)
            nisa.dma_copy(dst=loc_tile[0:full_rows], src=loc_rows[rows].reshape_dim(0, (full_rows, queries_per_row)))
            nisa.dma_copy(dst=aw_tile[0:full_rows], src=aw_rows[rows].reshape_dim(0, (full_rows, queries_per_row)))
        if remainder > 0:
            rows = slice(r0 + full_rows * queries_per_row, r0 + n_queries)
            nisa.dma_copy(dst=loc_tile[full_rows : full_rows + 1, 0:remainder], src=loc_rows[rows].expand_dim(0))
            nisa.dma_copy(dst=aw_tile[full_rows : full_rows + 1, 0:remainder], src=aw_rows[rows].expand_dim(0))

    def coordinates(item, slot, level):
        """Item's corner offsets and bilinear x attention weights, query rows on the partitions, then transposed to
        one list per head: entry (column j, k') of head h = (query, x offset e, point, row offset r)."""
        ring = item % 3
        H, W = shapes[level]
        padded_width = W + _PAD_COLUMNS
        locations = (
            loc_tiles[slot].reshape_dim(2, (N_h, N_l, N_p, 2)).permute((0, 2, 1, 3, 4, 5))
        )  # [P, N_h, queries_per_row, N_l, N_p, 2]
        weights = aw_tiles[slot].reshape_dim(2, (N_h, N_l, N_p)).permute((0, 2, 1, 3, 4))
        for axis in range(2):
            size = W if axis == 0 else H
            nisa.tensor_scalar(
                dst=xy[:, axis].reshape_dim(1, (N_h, queries_per_row, N_p)),
                data=locations.select(3, level).select(4, axis),
                op0=nl.multiply,
                operand0=float(size),
                op1=nl.add,
                operand1=-0.5,
            )
        # Non-finite coordinates: 0 * x is NaN there and 0 elsewhere. NaN ones move to -1.5 before the floor (a NaN
        # offset is undefined); every non-finite sample then reads the NaN block (below). Its weights stay finite: the
        # weight copies on the Tensor Engine multiply every head's weights by the other heads' zeros.
        nisa.tensor_scalar(dst=nan_terms, data=xy, op0=nl.multiply, operand0=0.0)
        nisa.tensor_tensor(dst=not_nan, data1=xy, data2=xy, op=nl.equal)
        nisa.tensor_tensor(dst=nan_terms[:, 0], data1=nan_terms[:, 0], data2=nan_terms[:, 1], op=nl.add)
        nisa.tensor_tensor(dst=finite, data1=nan_terms[:, 0], data2=nan_terms[:, 0], op=nl.equal)
        for axis in range(2):
            size = W if axis == 0 else H
            # Past -1.5 or size + 0.5 both corners read padding: clamping keeps the offsets inside the plane.
            nisa.tensor_scalar(
                dst=xy[:, axis],
                data=xy[:, axis],
                op0=nl.maximum,
                operand0=-_CLAMP,
                op1=nl.minimum,
                operand1=float(size) + _CLAMP - 1.0,
            )
        nisa.tensor_copy_predicated(dst=xy, src=-_CLAMP, predicate=not_nan, reverse_pred=True)
        _floor(floors, xy, floor_tmp, nisa.engine.vector)
        nisa.tensor_tensor(dst=fractions[:, 1], data1=xy, data2=floors, op=nl.subtract)
        nisa.tensor_scalar(
            dst=fractions[:, 0], data=fractions[:, 1], op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0
        )  # fractions[:, e, axis]: weight of offset e along the axis
        nisa.activation(
            dst=attention.reshape_dim(1, (N_h, queries_per_row, N_p)), op=nl.copy, data=weights.select(3, level)
        )
        nisa.tensor_tensor(
            dst=y_weights, data1=fractions[:, :, 1], data2=attention.expand_dim(1).broadcast(1, 2), op=nl.multiply
        )
        nisa.tensor_scalar(
            dst=row_base,
            data=floors[:, 1],
            op0=nl.multiply,
            operand0=float(padded_width),
            op1=nl.add,
            operand1=float(_PAD_BEFORE * padded_width + _PAD_BEFORE),
        )
        nisa.tensor_tensor(dst=corner_base, data1=row_base, data2=floors[:, 0], op=nl.add)
        nisa.tensor_copy_predicated(
            dst=corner_base, src=float(_nan_block_start(H, W)), predicate=finite, reverse_pred=True
        )
        base = corner_base.reshape_dim(1, (N_h, queries_per_row, N_p))
        x_weight = [fractions[:, e, 0].reshape_dim(1, (N_h, queries_per_row, N_p)) for e in range(2)]
        y_weight = [y_weights[:, r].reshape_dim(1, (N_h, queries_per_row, N_p)) for r in range(2)]
        for e in range(2):
            for r in range(2):
                corner = float(e + r * padded_width)
                if queries_per_row == 1:  # (column, k') = (e, (point, r))
                    dst_offsets = corner_offsets[ring][:, e].reshape_dim(2, (N_p, 2))[:, :, :, r]
                    dst_weights = corner_weights[ring][:, e].reshape_dim(2, (N_p, 2))[:, :, :, r]
                    nisa.tensor_scalar(dst=dst_offsets, data=base[:, :, 0], op0=nl.add, operand0=corner)
                    nisa.tensor_tensor(
                        dst=dst_weights, data1=x_weight[e][:, :, 0], data2=y_weight[r][:, :, 0], op=nl.multiply
                    )
                    continue
                half_queries = queries_per_row // 2
                for column in range(2):  # (column, k') = (query // half, (query % half, e, point, r))
                    queries = slice(column * half_queries, (column + 1) * half_queries)
                    view = (half_queries, 2, N_p, 2)
                    dst_offsets = corner_offsets[ring][:, column].reshape_dim(2, view)[:, :, :, e, :, r]
                    dst_weights = corner_weights[ring][:, column].reshape_dim(2, view)[:, :, :, e, :, r]
                    nisa.tensor_scalar(dst=dst_offsets, data=base[:, :, queries], op0=nl.add, operand0=corner)
                    nisa.tensor_tensor(
                        dst=dst_weights,
                        data1=x_weight[e][:, :, queries],
                        data2=y_weight[r][:, :, queries],
                        op=nl.multiply,
                    )
        for column in range(2):
            transpose(psum_coords[:, column], corner_offsets[ring][:, column].reshape((_P_MAX, _P_MAX)))
            transpose(psum_coords[:, 2 + column], corner_weights[ring][:, column].reshape((_P_MAX, _P_MAX)))
        nisa.activation(dst=head_weights, op=nl.copy, data=psum_coords[:, 2:4].permute((0, 2, 1)))

    def coordinates_tail(item):
        """Item's per-head offsets to uint16 and weights to bfloat16 (Vector Engine)."""
        ring = item % 3
        nisa.tensor_copy(
            dst=offsets[ring].reshape((_P_MAX, _P_MAX, 2)),
            src=psum_coords[:, 0:2].permute((0, 2, 1)),
            engine=nisa.engine.vector,
        )
        nisa.tensor_copy(dst=head_weights_bf16[ring], src=head_weights, engine=nisa.engine.vector)

    def gather(item, level):
        """Every corner of item: one tensor-indirection copy of 4096 packed pixels per partition. The Vector Engine
        copies the 32-bit words unchanged; a float32 copy would rewrite the pairs whose odd channel is inf or NaN.
        One buffer: the gather and the blend that reads it both run on the Vector Engine, in order."""
        nisa.tensor_copy(dst=gathered, src=planes[level].indirect(offsets[item % 3]), engine=nisa.engine.vector)

    def expand(item):
        """PE copies item's bfloat16 weights onto every partition of their head (16 matmuls of 256 columns, in 4 rounds
        of 4 PSUM rows); the Scalar Engine evacuates them to expanded [(h, c), row, column, k']."""
        ring = item % 3
        dst = expanded[item % 2]
        for round_idx in range(4):
            psum = psum_weights[round_idx % 2]
            for entry_idx in range(4):
                entry = 4 * round_idx + entry_idx
                nisa.nc_matmul(
                    dst=psum[:, entry_idx],
                    stationary=select[:, entry],
                    moving=head_weights_bf16[ring].reshape((_P_MAX, 2 * _P_MAX)),
                    accumulate=False,
                )
            nisa.activation(
                dst=dst[:, :, :, 4 * round_idx : 4 * round_idx + 4],
                op=nl.copy,
                data=psum.reshape_dim(2, (_P_MAX, 2)).permute((0, 2, 3, 1)),
            )

    def blend(item, accumulator, first_level):
        """Per 32 query rows: gathered pairs x expanded weights (float32), summed over (x offset, point, row offset)
        per query into accumulator [(h, c), query, channel of the pair]."""
        weights_tile = expanded[item % 2]
        for row0 in range(0, _P_MAX, _BLEND_ROWS):
            columns = slice(row0 * _ENTRIES, (row0 + _BLEND_ROWS) * _ENTRIES)
            pairs = gathered[:, columns].view(nl.bfloat16)
            pairs = pairs.reshape((_P_MAX, _BLEND_ROWS * queries_per_row, entries_per_query, 2))
            nisa.tensor_tensor(
                dst=products.permute((0, 1, 3, 2)),
                data1=pairs,
                data2=weights_tile[:, row0 : row0 + _BLEND_ROWS]
                .reshape((_P_MAX, _BLEND_ROWS * queries_per_row, entries_per_query))
                .expand_dim(3)
                .broadcast(3, 2),
                op=nl.multiply,
            )
            queries = accumulator[:, row0 * queries_per_row : (row0 + _BLEND_ROWS) * queries_per_row]
            if first_level:
                nisa.tensor_reduce(dst=queries, op=nl.add, data=products, axis=(3,))
            else:
                partial = partial_sums[(row0 // _BLEND_ROWS) % 2]
                nisa.tensor_reduce(dst=partial, op=nl.add, data=products, axis=(3,))
                nisa.tensor_tensor(dst=queries, data1=queries, data2=partial, op=nl.add)

    def store(accumulator, batch, tile):
        """Query tile to HBM: PE transposes accumulator back to [query, channel], the Scalar Engine casts it."""
        q0 = tile * queries_per_tile
        n_queries = min(queries_per_tile, N_q - q0)
        for block in range(div_ceil(n_queries, _P_MAX)):
            block_rows = min(_P_MAX, n_queries - block * _P_MAX)
            for half in range(2):
                transpose(psum_output[:, half], accumulator[:, block * _P_MAX : (block + 1) * _P_MAX, half])
            out_tile = out_tiles[block % 2]
            nisa.activation(dst=out_tile.reshape((_P_MAX, _P_MAX, 2)), op=nl.copy, data=psum_output.permute((0, 2, 1)))
            r0 = batch * N_q + q0 + block * _P_MAX
            nisa.dma_copy(dst=out_rows[r0 : r0 + block_rows, :], src=out_tile[0:block_rows, :])

    # Items (query tile, level), software-pipelined: iteration i runs the coordinates of item i + 2, the weight copies
    # of item i + 1, the blend of item i, the gather of item i + 1 and the coordinates' tail of item i + 2, so each
    # engine's in-order stream overlaps the others'. Offsets and the bfloat16 head weights rotate over 3 slots, the
    # expanded weights over 2; the gather has one buffer.
    items = [(slot, tile, level) for slot, tile in enumerate(query_tiles) for level in range(N_l)]
    n_items = len(items)

    def front(item):
        slot, tile, level = items[item]
        if level == 0:
            load_queries(slot % 2, batch, tile)
        coordinates(item, slot % 2, level)

    for batch in batches:
        relayout(batch)
        front(0)
        coordinates_tail(0)
        if n_items > 1:
            front(1)
            coordinates_tail(1)
        expand(0)
        gather(0, items[0][2])
        for item in range(n_items):
            slot, tile, level = items[item]
            if item + 2 < n_items:
                front(item + 2)
            if item + 1 < n_items:
                expand(item + 1)
            accumulator = accumulators[slot % 2]
            blend(item, accumulator, level == 0)
            if item + 1 < n_items:
                gather(item + 1, items[item + 1][2])
            if item + 2 < n_items:
                coordinates_tail(item + 2)
            if level == N_l - 1:
                store(accumulator, batch, tile)
    return output


def _zero_padding(plane: nl.NkiTensor, H: int, W: int):
    """Zero a plane's padding (the relayout writes the interior): the rows above and below, the spare pixel, and the
    columns left and right of each interior row, in chunks spanning at most _MEMSET_ELEMENTS pixels; then fill the NaN
    block."""
    padded_width = W + _PAD_COLUMNS
    bottom = (_PAD_BEFORE + H) * padded_width
    nan_start = _nan_block_start(H, W)
    for start, stop in ((0, _PAD_BEFORE * padded_width), (bottom, nan_start)):
        for chunk in range(start, stop, _MEMSET_ELEMENTS):
            nisa.memset(dst=plane[:, chunk : min(stop, chunk + _MEMSET_ELEMENTS)], value=0, engine=nisa.engine.gpsimd)
    nisa.memset(dst=plane[:, nan_start : _plane_elements(H, W)], value=_NAN_PAIR, engine=nisa.engine.gpsimd)
    rows_per_chunk = max(1, _MEMSET_ELEMENTS // padded_width)
    for y0 in range(0, H, rows_per_chunk):
        rows = min(rows_per_chunk, H - y0)
        first = (_PAD_BEFORE + y0) * padded_width
        block = plane[:, first : first + rows * padded_width].reshape((_P_MAX, rows, padded_width))
        nisa.memset(dst=block[:, :, 0:_PAD_BEFORE], value=0, engine=nisa.engine.gpsimd)
        nisa.memset(dst=block[:, :, _PAD_BEFORE + W : padded_width], value=0, engine=nisa.engine.gpsimd)


@dataclass(frozen=True)
class _Buffer:
    """One SBUF work buffer of the plan: copies of [128, *free_shape] of dtype, each copy_bytes apart from address."""

    name: str
    free_shape: tuple
    dtype: str
    copies: int
    address: int
    copy_bytes: int


@dataclass(frozen=True)
class _SbPlan:
    """The kernel's SBUF layout for one call (bytes per partition): planes from the top of the budget down, work
    buffers from 0 up."""

    plane_elements: tuple
    plane_addresses: tuple
    buffers: tuple
    work_bytes: int
    plane_bytes: int
    budget: int

    @property
    def fits(self) -> bool:
        return self.work_bytes <= self.budget // _ALIGN * _ALIGN - self.plane_bytes


def _aligned(n_bytes: int) -> int:
    return get_ceil_aligned_size(n_bytes, _ALIGN)


def _nan_block_start(H: int, W: int) -> int:
    """First pixel of the NaN block: the four corners of a sample at it, start + (0, 1, W + 3, W + 4), stay inside."""
    return (H + _PAD_ROWS) * (W + _PAD_COLUMNS) + _PAD_SPARE


def _plane_elements(H: int, W: int) -> int:
    return _nan_block_start(H, W) + W + _PAD_COLUMNS + 2


def _sb_plan(
    n_levels: int, n_points: int, loc_dtype: str, aw_dtype: str, budget: int, spatial_shapes: tuple
) -> _SbPlan:
    """The SBUF layout of a call, the same on the host and while tracing (the buffers the kernel allocates, at the
    addresses it uses), for a supported point count and location and weight dtypes."""
    points = n_points
    queries_per_row = _GROUP // (2 * points)
    K = _HEADS * n_levels * points
    S = _HEADS * queries_per_row * points
    E = _HEADS * _HEAD_CHANNELS
    plane_elements = tuple(_plane_elements(H, W) for H, W in spatial_shapes)
    plane_bytes = sum(_aligned(n * sizeinbytes("uint32")) for n in plane_elements)
    addresses = []
    top = budget // _ALIGN * _ALIGN
    for n in plane_elements:
        top = top - _aligned(n * sizeinbytes("uint32"))
        addresses.append(top)
    specs = [
        ("locations", (queries_per_row, 2 * K), loc_dtype, 2),
        ("weights", (queries_per_row, K), aw_dtype, 2),
        ("xy", (2, S), "float32", 1),
        ("nan_terms", (2, S), "float32", 1),
        ("not_nan", (2, S), "uint8", 1),
        ("finite", (S,), "uint8", 1),
        ("floors", (2, S), "float32", 1),
        ("floor_tmp", (2, S), "float32", 1),
        ("fractions", (2, 2, S), "float32", 1),
        ("y_weights", (2, S), "float32", 1),
        ("attention", (S,), "float32", 1),
        ("row_base", (S,), "float32", 1),
        ("corner_base", (S,), "float32", 1),
        ("corner_weights", (2, _HEADS, _GROUP), "float32", 3),
        ("corner_offsets", (2, _HEADS, _GROUP), "float32", 3),
        ("offsets", (2 * _P_MAX,), "uint16", 3),
        ("head_weights", (_P_MAX, 2), "float32", 1),
        ("head_weights_bf16", (_P_MAX, 2), "bfloat16", 3),
        ("gathered", (_P_MAX * _ENTRIES,), "uint32", 1),
        ("expanded", (_P_MAX, 2, _GROUP), "bfloat16", 2),
        ("products", (_BLEND_ROWS * queries_per_row, 2, 4 * points), "float32", 1),
        ("partial_sums", (_BLEND_ROWS * queries_per_row, 2), "float32", 2),
        ("accumulators", (_P_MAX * queries_per_row, 2), "float32", 2),
        ("out_tiles", (E,), "bfloat16", 2),
        ("relayout_stage", (_MAX_LEVEL_WIDTH // _P_MAX, E), "bfloat16", 2),
        ("identity_bf16", (_P_MAX,), "bfloat16", 1),
        ("identity_f32", (_P_MAX,), "float32", 1),
        ("select", (_GROUP, _P_MAX), "bfloat16", 1),
    ]
    buffers = []
    address = 0
    for name, free_shape, dtype, copies in specs:
        n_elements = 1
        for d in free_shape:
            n_elements = n_elements * d
        copy_bytes = _aligned(n_elements * sizeinbytes(dtype))
        buffers.append(_Buffer(name, free_shape, dtype, copies, address, copy_bytes))
        address = address + copies * copy_bytes
    return _SbPlan(plane_elements, tuple(addresses), tuple(buffers), address, plane_bytes, budget)


def _unsupported_reason(
    n_heads: int,
    c_head: int,
    n_points: int,
    spatial_shapes: tuple,
    value_dtype: str,
    loc_dtype: str,
    aw_dtype: str,
    value_layout: str,
    sampling_locations_layout: str,
    align_corners: bool,
    padding_mode: str,
):
    """Why the kernel does not run a call, or None, before its SBUF layout: the checks it makes while tracing, apart
    from the target, the tensors' consistency and the fit (see _support)."""
    if value_layout != "BLNC" or sampling_locations_layout != "BQHLP2":
        return f"BLNC values and BQHLP2 locations only, got {value_layout} and {sampling_locations_layout}"
    if padding_mode != "zeros" or align_corners:
        return f"zeros padding with align_corners=False only, got {padding_mode=} and {align_corners=}"
    if n_heads != _HEADS or c_head != _HEAD_CHANNELS or value_dtype != "bfloat16":
        return f"8 heads of 32 bfloat16 channels only, got {n_heads} x {c_head} {value_dtype}"
    if loc_dtype not in _COORD_DTYPES or aw_dtype not in _COORD_DTYPES:
        return f"bfloat16, float16 or float32 locations and weights only, got {loc_dtype} and {aw_dtype}"
    if n_points not in _POINTS:
        return f"N_p must be 1, 2, 4 or 8, got {n_points}"
    if len(spatial_shapes) == 0:
        return "at least one level"
    for H, W in spatial_shapes:
        if H < 1 or W < 1 or W > _MAX_LEVEL_WIDTH:
            return f"levels must be 1 to {_MAX_LEVEL_WIDTH} pixels wide, got {H} x {W}"
        if _plane_elements(H, W) > _MAX_PLANE_ELEMENTS:
            return (
                f"a level's padded plane must have at most {_MAX_PLANE_ELEMENTS} pixels (uint16 offsets), got {H} x {W}"
            )
    return None


def _support(
    n_heads: int,
    c_head: int,
    n_points: int,
    spatial_shapes: tuple,
    value_dtype: str,
    loc_dtype: str,
    aw_dtype: str,
    value_layout: str,
    sampling_locations_layout: str,
    align_corners: bool,
    padding_mode: str,
    sbuf_bytes: int,
):
    """(shapes, sb_plan, reason) of a call against sbuf_bytes of SBUF per partition: the kernel and sbuf_gather_supported
    both decide through it. reason is None when the kernel runs the call; sb_plan is None when a check before the SBUF
    layout fails."""
    shapes = tuple(tuple(int(d) for d in shape) for shape in spatial_shapes)
    reason = _unsupported_reason(
        n_heads, c_head, n_points, shapes, value_dtype, loc_dtype, aw_dtype, value_layout, sampling_locations_layout,
        align_corners, padding_mode,
    )  # fmt: skip
    if reason is not None:
        return shapes, None, reason
    sb_plan = _sb_plan(len(shapes), n_points, loc_dtype, aw_dtype, sbuf_bytes, shapes)
    if not sb_plan.fits:
        reason = (
            f"the planes ({sb_plan.plane_bytes} bytes per partition) and work buffers ({sb_plan.work_bytes}) do not fit "
            f"the {sb_plan.budget} bytes of SBUF per partition"
        )
    return shapes, sb_plan, reason


def sbuf_gather_supported(
    n_heads: int,
    c_head: int,
    n_points: int,
    spatial_shapes: tuple,
    value_dtype: str,
    loc_dtype: str,
    aw_dtype: str,
    value_layout: str = "BLNC",
    sampling_locations_layout: str = "BQHLP2",
    align_corners: bool = False,
    padding_mode: str = "zeros",
    sbuf_bytes: int = _TRN3_SBUF_BYTES,
) -> bool:
    """
    Whether ms_deformable_attention_sbuf_gather runs a call on trn3, decided on the host as the kernel decides it while
    tracing (same checks, same SBUF plan).

    Args:
        n_heads, c_head, n_points (int): N_h, C_h and N_p.
        spatial_shapes (tuple): (H_i, W_i) of each level.
        value_dtype, loc_dtype, aw_dtype (str): dtype names, such as "bfloat16".
        value_layout, sampling_locations_layout, align_corners, padding_mode: as the kernel's arguments.
        sbuf_bytes (int): SBUF budget per partition, trn3's by default.

    Returns:
        bool: True when the kernel accepts the call.
    """
    _, _, reason = _support(
        n_heads, c_head, n_points, spatial_shapes, value_dtype, loc_dtype, aw_dtype, value_layout,
        sampling_locations_layout, align_corners, padding_mode, sbuf_bytes,
    )  # fmt: skip
    return reason is None
