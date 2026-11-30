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

"""GLM5.3 MTP-layer prologue: masked embedding, the two input norms, and ``eh_proj``.

This is the part of the multi-token-prediction (speculative-decode draft) layer that comes BEFORE
the decoder block. The reference computes::

    e = inputs_embeds * (positions != 0)     # position 0 has no predecessor to predict from
    h = previous_hidden                      # the target model's post-final-norm hidden state
    x = concat(enorm(e), hnorm(h)) @ eh_proj  # [T, 2H] @ [2H, H] -> [T, H]

and ``x`` is then the ordinary ``hidden_states`` input of a decoder layer, i.e. what
``experimental/glm53/attention_block.py`` takes as ``x_shard``.

EVERY TENSOR HERE IS bfloat16, and that is a property of the checkpoint rather than a choice.
``quantization_config.exclude`` lists all 781 quantizable modules of ``model.layers.78`` --
including ``eh_proj`` -- so the whole MTP layer ships unquantized. The safetensors header confirms
it: ``eh_proj.weight`` is ``BF16 [6144, 12288]`` and ``enorm.weight`` / ``hnorm.weight`` are
``BF16 [6144]``. There are no micro-scales to carry and nothing to dequantize, which is why this
kernel is plain ``nc_matmul`` and shares no code with the MX projection packages.

Note the WEIGHT ORIENTATION. The checkpoint stores ``eh_proj.weight`` as ``[out, in]`` = ``[H,
2H]``, PyTorch's ``nn.Linear`` convention with ``y = x @ W.T``. This kernel takes the transpose,
``[2H, H]``, matching every other projection weight in the GLM5.3 tree (``wq_a``, ``wq_b``,
``o_proj``) and what the store builder already produces with ``.T`` + ``ascontiguousarray``.

THE CONCAT IS NEVER MATERIALIZED. ``concat(e, h) @ W`` equals ``e @ W[:H] + h @ W[H:]``, so the
two halves only have to share one PSUM accumulation. Concretely, the contraction is walked as
``2H / 128`` partition tiles and tile ``k`` reads its stationary operand from ``e``'s transposed
tiles when ``k < H / 128`` and from ``h``'s otherwise, pairing with rows ``[128k, 128k + 128)`` of
the weight either way. The reference concatenates only because ``torch.nn.Linear`` takes one
tensor; nothing downstream needs the ``[T, 2H]`` row to exist, and not building it saves a
``[128, 12288]`` SBUF tile.

T is read off the inputs and bounded only by the PE array's stationary free dimension (128). The
gigakernel runs it on the query group's sequences' rows: 8 S at MTP_0 and S at each later draft
step, with S = 1 at CP8 and 2 at the CP4 pair.

``eh_proj`` IS COLUMN-SHARDED: pass ``[2H, H_out]`` with ``H_out = H / N`` and the kernel returns
``[T, H_out]``, each element a complete dot product over the full 2H. Replicated the weight is 151 MB
read per rank to produce ONE row (~3.0 ms over 7 draft steps); at N = 8 it is 18.9 MB (~0.38 ms). No
input collective is needed -- both halves of the concat are already replicated per rank.

The AllGather that rebuilds ``[T, H]`` lives in the composing layer (``experimental/glm53/mtp_block.py``),
and N is the 8-rank query group there: a feature-axis gather is only valid across ranks holding the
same token rows.

No collectives in this kernel. LNC2 only: the two programs split the ``H_out`` output columns, each
reading and writing its half.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ..attention.mla_tkg.mla_decode_constants import F_MAX, P_MAX
from ..attention.mla_tkg.mla_proj_primitives import broadcast_row_values, transpose_into_k_tiles
from ..utils.kernel_assert import kernel_assert
from ..utils.tiled_range import TiledRange
from ..utils.trace_names import unique_name

_ERROR_PREFIX = "[GLM5.3 MTP Prologue Kernel]"

MAX_TOKENS = P_MAX
"""Token cap. T is the stationary operand's free dimension in every ``eh_proj`` matmul, and the PE
array is 128 wide."""


@nki.jit
def mtp_prologue(
    inputs_embeds: nl.NkiTensor,
    previous_hidden: nl.NkiTensor,
    positions: nl.NkiTensor,
    enorm_weights: nl.NkiTensor,
    hnorm_weights: nl.NkiTensor,
    eh_proj_weights: nl.NkiTensor,
    eps: float = 1e-5,
    output_dtype: nki.dtype = None,
) -> nl.NkiTensor:
    """
    Compute the GLM5.3 MTP layer's pre-block input from the draft token and the target's hidden.

    Usage:
        Tuned for: GLM5.3 MTP layer 78 on Trn2, bf16 checkpoint weights, eh_proj column-sharded over 8 ranks, LNC=2
        Applicable to: any DeepSeek-style MTP head whose prologue is enorm/hnorm + one projection

    Dimensions:
        T: Rows to project (8 S at MTP_0, S at a later draft step; bounded by 128)
        H: Hidden dimension (6144), the input width and half the contraction
        H_out: Output features this rank produces, ``H / N`` (768 at ``N`` = 8); even, so the two
            programs split it

    Args:
        inputs_embeds (nl.NkiTensor): [T, H] @ HBM. ``embed_tokens[input_ids]`` for the draft
            token of each slot. The vocabulary gather stays outside: the table is 1.9 GB and the
            reference itself takes precomputed embeds whenever the table is not replicated on-rank.
        previous_hidden (nl.NkiTensor): [T, H] @ HBM. The hidden state fed back from the previous
            model, POST its final RMSNorm -- for draft step 0 that is the target model's own
            output, for later steps the MTP layer's after ``shared_head.norm``; ``hnorm`` is applied here.
        positions (nl.NkiTensor): [T, 1] int32 @ HBM. Absolute sequence position of each slot.
            Only tested against zero: a token at position 0 has no predecessor, so the reference
            masks its embedding to zero and leaves the projection to run on ``hnorm`` alone. In a
            replay from a long prompt no slot is ever at position 0, so this path is dead in
            production and only a unit arm can cover it.
        enorm_weights (nl.NkiTensor): [1, H] @ HBM. ``enorm.weight``, applied to the masked
            embedding. bf16 in the checkpoint; loaded into an fp32 SBUF tile, so either dtype works.
        hnorm_weights (nl.NkiTensor): [1, H] @ HBM. ``hnorm.weight``, applied to ``previous_hidden``.
        eh_proj_weights (nl.NkiTensor): [2H, H_out] @ HBM. ``eh_proj.weight`` TRANSPOSED from the
            checkpoint's ``[H, 2H]``, optionally column-sharded. Rows ``[0, H)`` contract against
            the normed embedding and rows ``[H, 2H)`` against the normed previous hidden, which is
            the column order ``concat(enorm_out, hnorm_out)`` implies. The COLUMNS are this rank's
            output features; ``H_out < H`` means a column shard and nothing else about the
            contraction changes.
        eps (float): RMSNorm epsilon, shared by both norms. GLM5.3's ``rms_norm_eps`` is 1e-5.
        output_dtype (nki.dtype): Output dtype. Defaults to ``inputs_embeds``' dtype.

    Returns:
        nl.NkiTensor: [T, H_out] @ shared HBM. Every element is a finished dot product over the
        whole ``2H`` contraction, so a column shard needs a concatenating AllGather to rebuild
        ``[T, H]`` -- never a sum. Each program writes its half of the columns.

    Notes:
        Both norms round-trip through fp32: they reduce in fp32 and scale by an fp32 gamma, then round
        once into the bf16 K tiles. Each ``eh_proj`` output tile
        accumulates over the whole contraction in one fp32 PSUM bank and is rounded once, on the
        drain. So there is exactly one bf16 rounding per norm and one on the output.

        The weight is streamed per output tile rather than hoisted, so each of its bytes is read
        exactly once; hoisting would need the whole shard resident.

    Pseudocode:
        e = inputs_embeds * (positions != 0)
        e = rmsnorm(e, enorm_weights, eps)
        h = rmsnorm(previous_hidden, hnorm_weights, eps)
        out = concat(e, h) @ eh_proj_weights        # fused as e @ W[:H] + h @ W[H:]
    """

    T, H = inputs_embeds.shape
    io_dtype = inputs_embeds.dtype
    if output_dtype is None:
        output_dtype = io_dtype

    _validate_mtp_prologue(inputs_embeds, previous_hidden, positions, enorm_weights, hnorm_weights, eh_proj_weights)

    # ═══════ masked embedding + enorm, and hnorm, each into the K tiles eh_proj reads ═══════
    # Each half is normed straight into the K tiles eh_proj contracts over, so k-tile i of the [T, 2H]
    # row the reference would build is embeds' tile i while i < H / P_MAX and hidden's tile
    # i - H / P_MAX after that.
    # The position-0 mask scales the row's inv_rms by 0 rather than zeroing the row first: a kept row
    # is untouched either way, and a dropped one comes out zero.
    embeds_sbuf = nl.ndarray((P_MAX, H), dtype=io_dtype, buffer=nl.sbuf)
    _load_rows_even(embeds_sbuf, inputs_embeds, T, H)
    embeds_tiles = _rmsnorm_k_tiles(embeds_sbuf, enorm_weights, T, H, eps, keep=_position_keep(positions, T))

    hidden_sbuf = nl.ndarray((P_MAX, H), dtype=io_dtype, buffer=nl.sbuf)
    _load_rows_even(hidden_sbuf, previous_hidden, T, H)
    hidden_tiles = _rmsnorm_k_tiles(hidden_sbuf, hnorm_weights, T, H, eps)

    # ═══════ eh_proj, contracting both halves into one accumulation ═══════

    H_out = eh_proj_weights.shape[1]
    # Named by shape: at LNC2 the backend pairs the two programs' shared tensors by name.
    out = nl.ndarray((T, H_out), dtype=output_dtype, buffer=nl.shared_hbm, name=unique_name(f"mtp_prologue_rows{T}"))
    # Each program reads and writes only its half of the weight's columns.
    cols = H_out // 2
    col0 = nl.program_id(0) * cols
    _eh_proj(out, embeds_tiles, hidden_tiles, eh_proj_weights, T, H, col0, cols, output_dtype)

    return out


def _load_rows_even(dst: nl.NkiTensor, src: nl.NkiTensor, T: int, H: int) -> None:
    """``src[0:T]`` into ``dst[0:T]``, and for an odd ``T`` row ``T - 1`` again into row ``T``.

    ``transpose_into_k_tiles`` packs a whole bank of transposes into one eviction only for an even
    row count; the padding row's columns are never read back.
    """
    if T == 1:
        nisa.dma_copy(dst=dst[0:2, 0:H], src=src[0:1, 0:H].broadcast(0, 2))
        return
    nisa.dma_copy(dst=dst[0:T, 0:H], src=src[0:T, 0:H])
    if T % 2:
        nisa.dma_copy(dst=dst[T : T + 1, 0:H], src=src[T - 1 : T, 0:H])


def _every(tiles: nl.NkiTensor, step: int, first: int, count: int) -> nl.NkiTensor:
    """Columns ``first, first + step, ..`` (``count`` of them) of an SBUF tile, on all partitions."""
    return tiles.ap(pattern=[[tiles.strides[0], P_MAX], [step, count]], offset=first)


def _rmsnorm_k_tiles(
    x_sbuf: nl.NkiTensor,
    gamma_hbm: nl.NkiTensor,
    T: int,
    H: int,
    eps: float,
    keep: nl.NkiTensor = None,
) -> nl.NkiTensor:
    """
    ``rmsnorm_inplace`` of rows ``[0, T)`` of ``x_sbuf``, returned in ``transpose_into_k_tiles``' layout:
    ``[P_MAX, (H / P_MAX) * T]``, column ``i * T + t`` holding ``normed[t, i * P_MAX + p]`` on partition ``p``.

    Bit-identical to normalizing the rows and then transposing them, but the scaling runs on all 128
    partitions instead of ``T``: each row's squares still reduce along its own lane in
    ``rmsnorm_inplace``'s order, the UNSCALED rows are transposed (a PE transpose is an exact copy),
    and each element then takes the same fp32 ``(x * inv_rms) * gamma`` in the K-tile layout. At
    ``T = 1`` the row-lane scaling was a 6144-element pass on one partition, ~6.6 us a norm.

    ``x_sbuf`` holds ``T + T % 2`` rows (``_load_rows_even``). ``keep`` ([T, 1] fp32 0/1), if given,
    multiplies each row's ``inv_rms``: a kept row is unchanged, and a dropped one comes out zero,
    what normalizing the zeroed row gives.
    """
    Tp = T + T % 2
    n_k = H // P_MAX
    squares = nl.ndarray((P_MAX, H), dtype=nl.float32, buffer=nl.sbuf)
    inv_rms = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(
        dst=squares[0:T, 0:H], op=nl.square, data=x_sbuf[0:T, 0:H], reduce_op=nl.add, reduce_res=inv_rms[0:T, 0:1]
    )
    nisa.activation(inv_rms[0:T, 0:1], op=nl.rsqrt, data=inv_rms[0:T, 0:1], scale=1.0 / H, bias=eps)
    if keep is not None:
        nisa.tensor_tensor(dst=inv_rms[0:T, 0:1], data1=inv_rms[0:T, 0:1], data2=keep[0:T, 0:1], op=nl.multiply)
    inv_bc = broadcast_row_values(inv_rms, T)

    x_tiles = transpose_into_k_tiles(x_sbuf[0:Tp, 0:H], Tp)
    # gamma in the same layout, through the same exact transpose; fp32 as load_gamma_broadcast's.
    gamma_rows = nl.ndarray((P_MAX, H), dtype=gamma_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=gamma_rows[0:2, 0:H], src=gamma_hbm[0:1, 0:H].broadcast(0, 2))
    gamma_tiles = transpose_into_k_tiles(gamma_rows[0:2, 0:H], 2)
    gamma_t = nl.ndarray((P_MAX, n_k), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=gamma_t[0:P_MAX, 0:n_k], src=_every(gamma_tiles, 2, 0, n_k))

    out = nl.ndarray((P_MAX, n_k * T), dtype=x_sbuf.dtype, buffer=nl.sbuf)
    for t in range(T):
        nisa.scalar_tensor_tensor(
            dst=_every(out, T, t, n_k),
            data=_every(x_tiles, Tp, t, n_k),
            op0=nl.multiply,
            operand0=inv_bc[0:P_MAX, t : t + 1],
            op1=nl.multiply,
            operand1=gamma_t[0:P_MAX, 0:n_k],
        )
    return out


def _position_keep(positions: nl.NkiTensor, T: int) -> nl.NkiTensor:
    """``[T, 1]`` fp32: 0 where the slot's position is 0, else 1. A token at position 0 has no predecessor, so the
    reference feeds the projection a zero embedding there."""
    positions_int = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=positions_int[0:T, 0:1], src=positions[0:T, 0:1])
    positions_float = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=positions_float[0:T, 0:1], src=positions_int[0:T, 0:1])
    keep = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=keep[0:T, 0:1], data=positions_float[0:T, 0:1], op0=nl.not_equal, operand0=0.0)
    return keep


def _eh_proj(
    out: nl.NkiTensor,
    embeds_tiles: nl.NkiTensor,
    hidden_tiles: nl.NkiTensor,
    eh_proj_weights: nl.NkiTensor,
    T: int,
    H: int,
    col0: int,
    H_out: int,
    output_dtype: nki.dtype,
) -> None:
    """
    Contracts the two normed halves through ``eh_proj`` and evicts columns ``col0 .. col0 + H_out``.

    ONE PSUM BANK IS LIVE AT A TIME, which is what lets the output be 6144 wide: the output loop is
    the OUTER one, so a bank is opened, accumulated over the whole ``2H`` contraction, drained, and
    reused. Hoisting the contraction outward instead would need ``H / F_MAX`` = 12 banks against
    the 8 that exist -- the same bound ``mla_proj_primitives.linear`` asserts and the same
    resolution ``mla_decode_out_proj`` uses for its 6144-wide hidden.

    ``H`` and ``H_out`` are DIFFERENT AXES, coinciding only when the weight is replicated: ``H`` sizes
    the contraction and therefore ``half_tiles``, the embedding/hidden boundary of the un-built concat;
    ``H_out`` sizes only the output loop and the eviction. Deriving ``half_tiles`` from ``H_out`` is
    the tempting error, and it is caught rather than silent -- any ``H_out < H`` sends later tiles past
    the end of the hidden tile array, which trace-time bounds checking rejects.

    Args:
        out (nl.NkiTensor): [T, H_out] @ shared HBM, written here.
        embeds_tiles (nl.NkiTensor): [P_MAX, (H / P_MAX) * T] transposed normed embedding.
        hidden_tiles (nl.NkiTensor): [P_MAX, (H / P_MAX) * T] transposed normed previous hidden.
        eh_proj_weights (nl.NkiTensor): [2H, H_out] @ HBM.
        T (int): Token count.
        H (int): Hidden dimension, half the contraction.
        col0 (int): First output column produced.
        H_out (int): Output columns produced.
        output_dtype (nki.dtype): Dtype of ``out``.

    Returns:
        None
    """

    half_tiles = H // P_MAX

    out_sbuf = nl.ndarray((P_MAX, H_out), dtype=output_dtype, buffer=nl.sbuf)
    for out_tile in TiledRange(H_out, F_MAX):
        out_start, out_end, out_size = out_tile.start_offset, out_tile.end_offset, out_tile.size

        acc_psum = nl.ndarray((P_MAX, F_MAX), dtype=nl.float32, buffer=nl.psum)
        is_first_matmul = True
        for k_tile in TiledRange(2 * H, P_MAX):
            k_start, k_end, k_size = k_tile.start_offset, k_tile.end_offset, k_tile.size

            # Which half of the un-built concat this contraction tile belongs to.
            if k_tile.index < half_tiles:
                stationary_tiles = embeds_tiles
                stationary_start = k_tile.index * T
            else:
                stationary_tiles = hidden_tiles
                stationary_start = (k_tile.index - half_tiles) * T

            # Streamed per output tile, not hoisted: each weight byte is read exactly once either
            # way at these token counts, and streaming holds 128 KB of SBUF instead of 151 MB.
            weight_sbuf = nl.ndarray((P_MAX, F_MAX), dtype=eh_proj_weights.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=weight_sbuf[0:k_size, 0:out_size],
                src=eh_proj_weights[k_start:k_end, col0 + out_start : col0 + out_end],
                dge_mode=nisa.dge_mode.none,
            )

            nisa.nc_matmul(
                dst=acc_psum[0:T, 0:out_size],
                stationary=stationary_tiles[0:k_size, stationary_start : stationary_start + T],
                moving=weight_sbuf[0:k_size, 0:out_size],
                accumulate=not is_first_matmul,
            )
            is_first_matmul = False

        nisa.tensor_copy(dst=out_sbuf[0:T, out_start:out_end], src=acc_psum[0:T, 0:out_size])

    nisa.dma_copy(dst=out[0:T, col0 : col0 + H_out], src=out_sbuf[0:T, 0:H_out])


def _validate_mtp_prologue(
    inputs_embeds: nl.NkiTensor,
    previous_hidden: nl.NkiTensor,
    positions: nl.NkiTensor,
    enorm_weights: nl.NkiTensor,
    hnorm_weights: nl.NkiTensor,
    eh_proj_weights: nl.NkiTensor,
) -> None:
    """
    Rejects the launches and shapes this single-configuration kernel does not handle.

    Args:
        inputs_embeds (nl.NkiTensor): [T, H] embedding of each slot's draft token.
        previous_hidden (nl.NkiTensor): [T, H] previous model's post-final-norm hidden.
        positions (nl.NkiTensor): [T, 1] int32 positions.
        enorm_weights (nl.NkiTensor): [1, H] enorm gamma.
        hnorm_weights (nl.NkiTensor): [1, H] hnorm gamma.
        eh_proj_weights (nl.NkiTensor): [2H, H_out] transposed, column-sharded projection weight.

    Returns:
        None
    """

    # The two programs split the output columns: each computes and writes its half of ``out``.
    kernel_assert(
        nl.program_ndim() == 1 and nl.num_programs(axes=0) == 2,
        f"{_ERROR_PREFIX} runs as a one-dimensional LNC2 launch of two programs",
    )
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3,
        f"{_ERROR_PREFIX} only supports Trn2 (gen3) but got {nisa.get_nc_version()=}",
    )

    T, H = inputs_embeds.shape

    kernel_assert(
        T <= MAX_TOKENS,
        f"{_ERROR_PREFIX} T must be at most {MAX_TOKENS}, the PE array's stationary free dimension, got T={T}",
    )
    kernel_assert(
        H % P_MAX == 0,
        f"{_ERROR_PREFIX} H must be a multiple of {P_MAX} so the contraction tiles evenly, got H={H}",
    )
    kernel_assert(
        previous_hidden.shape == (T, H),
        f"{_ERROR_PREFIX} previous_hidden must be ({T}, {H}) to match inputs_embeds, got {previous_hidden.shape}",
    )
    kernel_assert(
        positions.shape == (T, 1),
        f"{_ERROR_PREFIX} positions must be ({T}, 1), got {positions.shape}",
    )
    kernel_assert(
        enorm_weights.shape == (1, H),
        f"{_ERROR_PREFIX} enorm_weights must be (1, {H}), got {enorm_weights.shape}",
    )
    kernel_assert(
        hnorm_weights.shape == (1, H),
        f"{_ERROR_PREFIX} hnorm_weights must be (1, {H}), got {hnorm_weights.shape}",
    )
    # Rows are the contraction and MUST be 2H; columns are this rank's output features and may be a
    # column shard. Asserting the row count is what catches the checkpoint's [H, 2H] orientation
    # being passed unTRANSPOSED, which is otherwise square-ish enough to compile and return noise.
    kernel_assert(
        len(eh_proj_weights.shape) == 2 and eh_proj_weights.shape[0] == 2 * H,
        f"{_ERROR_PREFIX} eh_proj_weights must be ({2 * H}, H_out) -- the checkpoint's [H, 2H] "
        f"TRANSPOSED, optionally column-sharded -- got {eh_proj_weights.shape}",
    )
    kernel_assert(
        1 <= eh_proj_weights.shape[1] <= H,
        f"{_ERROR_PREFIX} eh_proj_weights column count (H_out) must be in [1, {H}]: a column shard "
        f"is a SLICE of the {H} output features, got {eh_proj_weights.shape[1]}",
    )
    kernel_assert(
        eh_proj_weights.shape[1] % 2 == 0,
        f"{_ERROR_PREFIX} eh_proj_weights column count must be even so the two programs split it, "
        f"got {eh_proj_weights.shape[1]}",
    )
    kernel_assert(
        previous_hidden.dtype == inputs_embeds.dtype,
        f"{_ERROR_PREFIX} previous_hidden dtype {previous_hidden.dtype} must match inputs_embeds "
        f"dtype {inputs_embeds.dtype}",
    )
    kernel_assert(
        eh_proj_weights.dtype == inputs_embeds.dtype,
        f"{_ERROR_PREFIX} eh_proj_weights dtype {eh_proj_weights.dtype} must match inputs_embeds "
        f"dtype {inputs_embeds.dtype}; the MTP layer is unquantized bf16 end to end",
    )
