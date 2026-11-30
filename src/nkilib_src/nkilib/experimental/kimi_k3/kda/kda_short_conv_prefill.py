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

"""Input preparation of Kimi Delta Attention (KDA) prefill: the causal depthwise short convolution and SiLU of the
q, k and v channels, the per-head L2 norm of q and k, and head-major outputs for the chunked delta rule."""

import nki
import nki.isa as nisa
import nki.language as nl

from ....core.utils.allocator import sizeinbytes
from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import div_ceil, get_lnc_shard

# The channels hold q, k and v, in this order, each H * D wide; q and k are L2-normalized, v is not.
_NUM_QKV_PARTS = 3
_NUM_NORMED_PARTS = 2


@nki.jit
def kda_short_conv_prefill(
    qkv: nl.NkiTensor,
    conv_weight: nl.NkiTensor,
    n_heads: int,
    head_dim: int,
    q_scale: float,
    eps: float = 1e-6,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
    """
    Causal depthwise short convolution (FLA's ShortConvolution) and SiLU over the q, k and v channels of a KDA
    prefill chunk, continued from the W - 1 input rows before the chunk, then the L2 norm of every q and k head
    (q also times q_scale), written head-major for the chunked delta rule.

    Supported range: LNC 1 and 2; S >= 1 tokens, in whole 128-token tiles per program when S is a multiple of
    128 * n_programs (otherwise the last tile is partial); W >= 1 taps; C = 3 * H * D channels as long as the
    broadcast conv weights and the buffers of one 128-token tile fit the per-partition SBUF
    (nl.tile_size.sbuf_fmax_bytes, asserted). On trn2 with bf16 input and W = 4 that is C <= 3840 (H <= 10 at
    D = 128, D <= 1382 at H = 1), and W <= 17 at H = 3, D = 128. Designed for Kimi-K3's per-rank shapes: H = 3,
    D = 128, W = 4, S = 256 to 4096 at LNC 2.

    Dimensions:
        S: Number of new tokens (the prefill chunk)
        W: Convolution kernel width (taps)
        H: Number of heads in each of q, k and v
        D: Head dimension
        C: Number of channels, 3 * H * D: the H q heads, then the H k heads, then the H v heads

    Args:
        qkv (nl.NkiTensor): [S + W - 1, C] @ HBM, bfloat16, float16 or float32. The q, k and v projection output,
            token-major: rows 0 to W - 2 are the W - 1 input rows before this chunk (the convolution state, zeros
            for a new sequence), then the S rows of the chunk.
        conv_weight (nl.NkiTensor): [W, C] @ HBM, float32. Tap-major depthwise weights, the transpose of a torch
            Conv1d weight[:, 0, :]: output token s of channel c is sum_j qkv[s + j, c] * conv_weight[j, c].
        n_heads (int): H.
        head_dim (int): D.
        q_scale (float): Factor applied to q after its L2 norm (D ** -0.5 in KDA).
        eps (float): Added to every head's sum of squares before the rsqrt; must be positive. Default 1e-6.

    Returns:
        q (nl.NkiTensor): [H, S, D] @ HBM, float32. L2-normalized q heads times q_scale.
        k (nl.NkiTensor): [H, S, D] @ HBM, float32. L2-normalized k heads.
        v (nl.NkiTensor): [H, S, D] @ HBM, float32. The v heads of the SiLU output.

    Notes:
        - The library's other depthwise conv1d kernels do less of this layer. gdn_conv1d_prefill
          (experimental/gdn) reads channel-major [B, C, T] input, starts every sequence from zero left padding
          and returns conv + SiLU in the same layout; depthwise_conv1d_implicit_gemm (experimental/conv) is a
          general depthwise convolution of [N, C, 1, W] input. This kernel reads the projection matmul's
          token-major [S, C] output as is (no transpose), continues the convolution from the W - 1 rows before
          the chunk (chunked prefill), and fuses the L2 norm and the head-major [H, S, D] layout that a chunked
          delta-rule pass reads per head, which would otherwise be separate ops and a relayout.
        - Tokens sit on the 128 partitions and channels on the free axis. Tap j loads the same 128-token tile
          shifted by j rows, so the DMA does the time shift. The tap-major weights make each tap's broadcast to
          all partitions one contiguous read; channel-major weights would make it a stride-W element gather.
        - Tap products and sums run on the Vector Engine; SiLU, the squares with their per-head sums, the rsqrt and
          the v copies on the Scalar Engine. Each head's [128, D] tile is written as one contiguous block of its
          [S, D] output.
        - The convolution is computed in float32 in tap order, and its SiLU is rounded to the input dtype, as the
          model's convolution layer returns it. The norms are computed in float32.
        - The LNC programs take contiguous runs of 128-token tiles (get_lnc_shard); the last tile is partial when
          S is not a multiple of 128, and a program without rows writes nothing.
        - The kernel does not return the convolution state: the next chunk's qkv starts with the last W - 1 rows
          of this chunk's input.

    Pseudocode:
        for s in range(S):
            y[s, :] = silu(sum(qkv[s + j, :] * conv_weight[j, :] for j in range(W)))  # rounded to qkv.dtype
        for h in range(H):
            q[h] = l2norm(y[:, h * D : (h + 1) * D]) * q_scale
            k[h] = l2norm(y[:, (H + h) * D : (H + h + 1) * D])
            v[h] = y[:, (2 * H + h) * D : (2 * H + h + 1) * D]
        # l2norm(x) = x * rsqrt(sum(x * x, axis=-1) + eps)
    """
    P_MAX = nl.tile_size.pmax
    kernel_assert(len(qkv.shape) == 2, f"qkv must be 2-D [S + W - 1, C], got shape {qkv.shape}")
    kernel_assert(len(conv_weight.shape) == 2, f"conv_weight must be 2-D [W, C], got shape {conv_weight.shape}")
    ext_rows, C = qkv.shape
    W = conv_weight.shape[0]
    H, D = n_heads, head_dim
    kernel_assert(
        qkv.dtype == nl.bfloat16 or qkv.dtype == nl.float16 or qkv.dtype == nl.float32,
        f"qkv dtype must be bfloat16, float16 or float32, got {qkv.dtype}",
    )
    kernel_assert(conv_weight.dtype == nl.float32, f"conv_weight dtype must be float32, got {conv_weight.dtype}")
    kernel_assert(H >= 1 and D >= 1, f"n_heads and head_dim must be positive, got n_heads={H}, head_dim={D}")
    kernel_assert(
        C == _NUM_QKV_PARTS * H * D,
        f"qkv must have 3 * n_heads * head_dim = {_NUM_QKV_PARTS * H * D} channels (q, k, v), got {C}",
    )
    kernel_assert(
        W >= 1 and conv_weight.shape[1] == C,
        f"conv_weight must be [W, C] with W >= 1 and C = {C}, got shape {conv_weight.shape}",
    )
    S = ext_rows - (W - 1)
    kernel_assert(
        S >= 1,
        f"qkv must hold the W - 1 = {W - 1} rows before the chunk and at least one new row, got {ext_rows} rows",
    )
    kernel_assert(eps > 0.0, f"eps must be positive (an all-zero head is normalized by rsqrt(eps)), got {eps}")
    sbuf_bytes = _sbuf_bytes_per_partition(C=C, W=W, H=H, D=D, io_bytes=sizeinbytes(qkv.dtype))
    kernel_assert(
        sbuf_bytes <= nl.tile_size.sbuf_fmax_bytes,
        f"the conv weights and one 128-token tile need {sbuf_bytes} B per partition (C={C}, W={W}, "
        f"dtype={qkv.dtype}), over the {nl.tile_size.sbuf_fmax_bytes} B of SBUF per partition",
    )

    HD = H * D
    q = nl.ndarray((H, S, D), dtype=nl.float32, buffer=nl.shared_hbm)
    k = nl.ndarray((H, S, D), dtype=nl.float32, buffer=nl.shared_hbm)
    v = nl.ndarray((H, S, D), dtype=nl.float32, buffer=nl.shared_hbm)

    # This program's tokens: whole 128-token tiles, the last one partial when S is not a multiple of 128.
    shard_rows, shard_start = get_lnc_shard(S, alignment=P_MAX)
    n_tiles = div_ceil(shard_rows, P_MAX)

    # Every tap's weights on all partitions: one partition-broadcast (stride 0) DMA of the [W, C] weights.
    weight_sb = nl.ndarray((P_MAX, W * C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=weight_sb, src=conv_weight.ap(pattern=[[0, P_MAX], [1, W * C]], offset=0))

    for tile_idx in nl.affine_range(n_tiles):
        tile_start = shard_start + tile_idx * P_MAX
        tile_rows = min(P_MAX, shard_start + shard_rows - tile_start)

        # conv[s, :] = sum_j qkv[s + j, :] * conv_weight[j, :] in fp32, in tap order. Tap j is the token tile
        # loaded j rows further down: the DMA does the time shift.
        conv = nl.ndarray((P_MAX, C), dtype=nl.float32, buffer=nl.sbuf)
        for tap_idx in range(W):
            x_tap = nl.ndarray((P_MAX, C), dtype=qkv.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=x_tap[0:tile_rows, 0:C],
                src=qkv[tile_start + tap_idx : tile_start + tap_idx + tile_rows, 0:C],
            )
            w_tap = weight_sb[0:tile_rows, tap_idx * C : (tap_idx + 1) * C]
            if tap_idx == 0:
                nisa.tensor_tensor(
                    dst=conv[0:tile_rows, 0:C],
                    data1=x_tap[0:tile_rows, 0:C],
                    data2=w_tap,
                    op=nl.multiply,
                    engine=nisa.vector_engine,
                )
            else:
                product = nl.ndarray((P_MAX, C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(
                    dst=product[0:tile_rows, 0:C],
                    data1=x_tap[0:tile_rows, 0:C],
                    data2=w_tap,
                    op=nl.multiply,
                    engine=nisa.vector_engine,
                )
                nisa.tensor_tensor(
                    dst=conv[0:tile_rows, 0:C],
                    data1=conv[0:tile_rows, 0:C],
                    data2=product[0:tile_rows, 0:C],
                    op=nl.add,
                    engine=nisa.vector_engine,
                )

        # SiLU, rounded to the input dtype like the model's convolution output.
        act = nl.ndarray((P_MAX, C), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.activation(dst=act[0:tile_rows, 0:C], op=nl.silu, data=conv[0:tile_rows, 0:C])

        # q and k heads: x * rsqrt(sum(x * x) + eps) in fp32, q also times q_scale.
        for part_idx in range(_NUM_NORMED_PARTS):
            out = q if part_idx == 0 else k
            scale = q_scale if part_idx == 0 else 1.0
            for head_idx in range(H):
                head_col = part_idx * HD + head_idx * D
                head = nl.ndarray((P_MAX, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(
                    dst=head[0:tile_rows, 0:D],
                    src=act[0:tile_rows, head_col : head_col + D],
                    engine=nisa.vector_engine,
                )
                squares = nl.ndarray((P_MAX, D), dtype=nl.float32, buffer=nl.sbuf)
                sum_squares = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(
                    dst=squares[0:tile_rows, 0:D],
                    op=nl.square,
                    data=head[0:tile_rows, 0:D],
                    reduce_op=nl.add,
                    reduce_res=sum_squares[0:tile_rows, 0:1],
                    reduce_cmd=nisa.reduce_cmd.reset_reduce,
                )
                inv_norm = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(
                    dst=inv_norm[0:tile_rows, 0:1], op=nl.rsqrt, data=sum_squares[0:tile_rows, 0:1], bias=eps
                )
                normed = nl.ndarray((P_MAX, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=normed[0:tile_rows, 0:D],
                    data=head[0:tile_rows, 0:D],
                    op0=nl.multiply,
                    operand0=inv_norm[0:tile_rows, 0:1],
                    op1=nl.multiply,
                    operand1=scale,
                )
                nisa.dma_copy(dst=out[head_idx, tile_start : tile_start + tile_rows, 0:D], src=normed[0:tile_rows, 0:D])

        # v heads: the SiLU output as fp32.
        for head_idx in range(H):
            head_col = 2 * HD + head_idx * D
            v_head = nl.ndarray((P_MAX, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=v_head[0:tile_rows, 0:D],
                src=act[0:tile_rows, head_col : head_col + D],
                engine=nisa.scalar_engine,
            )
            nisa.dma_copy(dst=v[head_idx, tile_start : tile_start + tile_rows, 0:D], src=v_head[0:tile_rows, 0:D])

    return q, k, v


def _sbuf_bytes_per_partition(C: int, W: int, H: int, D: int, io_bytes: int) -> int:
    """SBUF bytes per partition of the broadcast conv weights plus every buffer of one 128-token tile."""
    fp32_bytes = sizeinbytes(nl.float32)
    weights = W * C * fp32_bytes
    taps = W * C * io_bytes
    products = (W - 1) * C * fp32_bytes
    conv_and_act = C * (fp32_bytes + io_bytes)
    # per q or k head: fp32 copy, squares and normalized tiles [D], the sum of squares and its rsqrt [1]
    qk_heads = _NUM_NORMED_PARTS * H * (3 * D + 2) * fp32_bytes
    v_heads = H * D * fp32_bytes
    return weights + taps + products + conv_and_act + qk_heads + v_heads
