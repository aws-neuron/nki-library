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

"""The Trn2 GLM5.3 decode MoE router and the MoE layer's LNC2 relay pipe IDs.

The router is the DeepSeek noaux router at ``n_group = topk_group = 1``, run on program 0 over the
residual tile; the dense two-level MoE (``moe_block``) takes its dense affinities.

Pipe IDs group ``sendrecv`` operations that complete together. Sharing one between relays that
are not in flight together, or with the expert's gate/up exchange (``moe_expert``), only orders
them; other layers keep their own IDs.
"""

import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from .residual_stream import residual_rows

_ERROR_PREFIX = "[GLM5.3 MoE Router]"
_P_MAX = 128
_PE_COLUMN_TILE_32 = 32
_PE_COLUMN_TILE_64 = 64
_LNC_CORES = (0, 1)
_AFFINITY_EP_RELAY_PIPE_ID = 0
_HIDDEN_EP_RELAY_PIPE_ID = 2
_HIDDEN_TP_RELAY_PIPE_ID = 3
_SHARED_RS_SOURCE_RELAY_PIPE_ID = 5
# Publishes the complete program-0 MoE result to program 1's owned hidden half.
_OUTPUT_PUBLICATION_RELAY_PIPE_ID = 6
_INPUT_PUBLICATION_RELAY_PIPE_ID = 7


# Router


def _glm53_router_topk_program0(
    normed: nl.NkiTensor,
    router_weights: nl.NkiTensor,
    router_bias: nl.NkiTensor,
    top_k: int,
    routed_scaling_factor: float,
    router_weights_sbuf: nl.NkiTensor,
) -> nl.NkiTensor:
    """Run exact noaux routing on the caller-designated single writer.

    This is the ``n_group=topk_group=1`` specialization of the DeepSeek noaux
    router. Group scoring and pruning are identities at that setting, so the
    helper goes directly from biased selection scores to global top-k.
    ``normed`` is a residual tile; see :func:`_glm53_router_scores`.
    ``router_weights_sbuf`` is the weights already loaded by :func:`load_router_weights_sbuf`. Returns the
    dense ``[T, E]`` bf16 affinities in SBUF.
    """
    T, H = residual_rows(normed)
    weight_H, E = router_weights.shape
    kernel_assert(weight_H == H, f"{_ERROR_PREFIX} router weight H={weight_H} must match H={H}")
    kernel_assert(T <= _P_MAX, f"{_ERROR_PREFIX} router T={T} must be <= {_P_MAX}")
    kernel_assert(H % _P_MAX == 0, f"{_ERROR_PREFIX} router H={H} must be divisible by {_P_MAX}")
    kernel_assert(E <= 512, f"{_ERROR_PREFIX} router E={E} must be <= 512")
    kernel_assert(E % 8 == 0, f"{_ERROR_PREFIX} router E={E} must be divisible by 8")
    kernel_assert(1 <= top_k and top_k <= 8, f"{_ERROR_PREFIX} router top_k={top_k} must be in [1, 8]")
    kernel_assert(normed.dtype == nl.bfloat16, f"{_ERROR_PREFIX} router input must be bf16")
    kernel_assert(router_weights.dtype == nl.bfloat16, f"{_ERROR_PREFIX} router weights must be bf16")
    kernel_assert(router_bias.dtype == nl.float32, f"{_ERROR_PREFIX} router correction bias must be fp32")

    scores_sbuf = _glm53_router_scores(normed, router_weights, router_weights_sbuf)
    for_choice_sbuf = _add_selection_bias(scores_sbuf, router_bias)
    affinity_sbuf = _threshold_affinity(scores_sbuf, for_choice_sbuf, routed_scaling_factor, top_k)

    affinity_bf16_sbuf = nl.ndarray((T, E), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=affinity_bf16_sbuf, src=affinity_sbuf)
    return affinity_bf16_sbuf


def _add_selection_bias(scores_sbuf: nl.NkiTensor, e_score_correction_bias: nl.NkiTensor) -> nl.NkiTensor:
    """
    Adds the correction bias, which steers selection only and never reaches the returned weights.

    The DeepSeek-V3 router's selection-bias step. The bias is ``[1, n_experts]`` and has to reach
    every token's partition, so it is broadcast with a ones-vector matmul on the Tensor engine;
    there is no on-chip partition broadcast.
    """
    n_tokens, n_experts = scores_sbuf.shape

    bias_sbuf = nl.ndarray((1, n_experts), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias_sbuf, src=e_score_correction_bias.reshape((1, n_experts)), dge_mode=nisa.dge_mode.none)

    ones_sbuf = nl.ndarray((1, n_tokens), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_sbuf, value=1.0)
    bias_psum = nl.ndarray((n_tokens, n_experts), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=bias_psum, stationary=ones_sbuf, moving=bias_sbuf, is_stationary_onezero=True)

    for_choice_sbuf = nl.ndarray((n_tokens, n_experts), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=for_choice_sbuf, data1=scores_sbuf, data2=bias_psum, op=nl.add)
    return for_choice_sbuf


def _threshold_affinity(
    scores_sbuf: nl.NkiTensor,
    for_choice_sbuf: nl.NkiTensor,
    routed_scaling_factor: float,
    top_k: int,
) -> nl.NkiTensor:
    """Normalized, scaled affinities of the experts whose ``for_choice`` is at least its top_k-th value.

    Without a tie at the top_k-th value that is exactly the top_k experts; with one it keeps every tied
    expert, so a row may route to more than top_k. It takes one pass over the experts instead of a
    top_k-deep one-hot compare-and-add unroll on the routing chain.
    """
    T, E = scores_sbuf.shape
    top_vals_sbuf = nl.ndarray((T, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=top_vals_sbuf, src=for_choice_sbuf)
    gathered_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=gathered_sbuf,
        data=for_choice_sbuf,
        op0=nl.greater_equal,
        operand0=top_vals_sbuf[:, top_k - 1 : top_k],
        op1=nl.multiply,
        operand1=scores_sbuf,
    )
    weight_sum_sbuf = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=weight_sum_sbuf, op=nl.add, data=gathered_sbuf, axis=1, keepdims=True)
    nisa.tensor_scalar(dst=weight_sum_sbuf, data=weight_sum_sbuf, op0=nl.add, operand0=1e-20)
    nisa.reciprocal(dst=weight_sum_sbuf, data=weight_sum_sbuf)
    affinity_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=affinity_sbuf,
        data=gathered_sbuf,
        op0=nl.multiply,
        operand0=weight_sum_sbuf,
        op1=nl.multiply,
        operand1=float(routed_scaling_factor),
    )
    return affinity_sbuf


def load_router_weights_sbuf(router_weights: nl.NkiTensor) -> nl.NkiTensor:
    """``router_weights`` [H, E] in the H-major SBUF layout :func:`_glm53_router_scores` contracts over.

    Loading them ahead of the norm keeps the 3 MB load off the norm-to-matmul chain. It runs on
    precomputed descriptors: generated on GpSimd it held program 0's GpSimd queue, which the attention
    exit's context exchange shares, ~10 us.
    """
    H, E = router_weights.shape
    weight_sbuf = nl.ndarray((_P_MAX, H // _P_MAX, E), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=weight_sbuf,
        src=router_weights.reshape_dim(dim=0, shape=(_P_MAX, H // _P_MAX)),
        dge_mode=nisa.dge_mode.none,
    )
    return weight_sbuf


def _glm53_router_scores(
    normed: nl.NkiTensor,
    router_weights: nl.NkiTensor,
    weight_sbuf: nl.NkiTensor,
) -> nl.NkiTensor:
    """Compute GLM BF16 router projection and sigmoid with FP32 accumulation.

    The matmul contracts H as ``P_MAX`` partitions by ``H1`` tiles, H-major: tile ``k`` holds
    ``h = p * H1 + k``. The residual tile ``normed`` (see ``residual_stream``) is already in that layout
    and is used as-is. ``weight_sbuf`` is the weights already loaded by :func:`load_router_weights_sbuf`.
    """
    T, H = residual_rows(normed)
    weight_H, E = router_weights.shape
    kernel_assert(weight_H == H, f"{_ERROR_PREFIX} router weight H={weight_H} must match H={H}")
    kernel_assert(normed.buffer == nl.sbuf, f"{_ERROR_PREFIX} the router reads the residual tile in SBUF")
    H1 = H // _P_MAX
    x_router_sbuf = normed

    if T <= _PE_COLUMN_TILE_32:
        column_tile = _PE_COLUMN_TILE_32
    elif T <= _PE_COLUMN_TILE_64:
        column_tile = _PE_COLUMN_TILE_64
    else:
        column_tile = _P_MAX
    n_bands = _P_MAX // column_tile

    logits_psum = nl.ndarray((_P_MAX, E), dtype=nl.float32, buffer=nl.psum)
    for h_tile in nl.affine_range(H1):
        band_offset = (h_tile % n_bands) * column_tile
        nisa.nc_matmul(
            dst=logits_psum[nl.ds(band_offset, T), :],
            stationary=x_router_sbuf.select(dim=2, index=h_tile),
            moving=weight_sbuf.select(dim=1, index=h_tile),
            tile_position=(0, band_offset),
            tile_size=(_P_MAX, column_tile),
            accumulate=(h_tile >= n_bands),
        )

    logits_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=logits_sbuf, src=logits_psum[0:T, :])
    for band in range(1, min(H1, n_bands)):
        nisa.tensor_tensor(
            dst=logits_sbuf,
            data1=logits_sbuf,
            data2=logits_psum[nl.ds(band * column_tile, T), :],
            op=nl.add,
        )

    scores_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=scores_sbuf, op=nl.sigmoid, data=logits_sbuf)
    return scores_sbuf
