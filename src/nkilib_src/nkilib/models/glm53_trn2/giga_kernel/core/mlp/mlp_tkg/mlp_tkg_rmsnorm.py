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

"""RMS norm of the decode MLP's HBM input into this program's H shard, in the [H0, T, H1_shard] layout."""

import nki.isa as nisa
import nki.language as nl

from ...utils.allocator import SbufManager
from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import get_verified_program_sharding_info

# DMA engine mode
_DGE_MODE_NONE = 3


def rmsnorm_tkg(
    input: nl.NkiTensor,
    gamma: nl.NkiTensor,
    output: nl.NkiTensor,
    hidden_scale: float,
    eps: float,
    sbm: SbufManager,
) -> nl.NkiTensor:
    """
    RMS norm in [H, T] layout (H on the partition dim, T on the free dim) for one program's H shard.

    Each program loads the full H of every token, so the sum of squares needs no cross-core
    exchange; the reduction across the H0 partitions is a matmul with an all-ones matrix.

    Args:
        input (nl.NkiTensor): [B, S, H] in HBM, with B x S at most ``TKG_MAX_TOKENS``.
        gamma (nl.NkiTensor): [1, H], Gamma tensor in HBM.
        output (nl.NkiTensor): [H0, T x shard_H1] in SBUF.
        hidden_scale (float): 1 / H for mean calculation.
        eps (float): Epsilon for numerical stability.
        sbm (SbufManager): SBUF memory manager.

    Returns:
        nl.NkiTensor: output viewed as [H0, T, shard_H1].
    """
    H0 = nl.tile_size.pmax
    kernel_assert(len(output.shape) == 2, f"output must be 2D, got {len(output.shape)}D")
    kernel_assert(output.shape[0] == H0, f"output partition dim must be {H0}, got {output.shape[0]}")
    kernel_assert((output.buffer == nl.sbuf), "output should be in sbuf")
    kernel_assert(len(input.shape) == 3 and input.buffer != nl.sbuf, "input must be [B, S, H] in HBM")

    sbm.open_scope()

    _, _, shard_id = get_verified_program_sharding_info("rmsnorm_tkg", (0, 1))

    T = input.shape[0] * input.shape[1]
    H = input.shape[2]
    H1 = H // H0
    shard_H1_dim = output.shape[1] // T
    shard_H = H0 * shard_H1_dim
    kernel_assert(shard_H1_dim < H1, "rmsnorm_tkg output must be this program's H shard")
    output = output.reshape_dim(dim=1, shape=[T, shard_H1_dim])

    # Gamma slice: this core's portion
    gamma = gamma.slice(dim=1, start=shard_id * shard_H, end=(shard_id + 1) * shard_H)

    inter_dtype = nl.float32

    # Load [T, H] from HBM to [H0, T, H1] in SBUF. HBM layout [T, H] = [T, num_shards, H0, H2],
    # loaded to [H0, T, num_shards, H2] = [H0, T, H1] via dma_copy.
    input_sb = sbm.alloc_heap(shape=(H0, T, H1), dtype=input.dtype, buffer=nl.sbuf, name="rmsnorm_ht_input")
    input_flat = input.flatten_dims(start_dim=0, end_dim=1)
    num_shards = H1 // shard_H1_dim
    H2 = shard_H1_dim
    input_hbm_view = input_flat.reshape_dim(dim=1, shape=[num_shards, H0, H2]).permute(dims=[2, 0, 1, 3])
    input_sb_reshaped = input_sb.reshape_dim(dim=2, shape=[num_shards, H2])
    nisa.dma_copy(dst=input_sb_reshaped, src=input_hbm_view, dge_mode=_DGE_MODE_NONE)

    # Gamma viewed as [1, H0, shard_H1] → select dim 0 → [H0, shard_H1] → dma_copy
    gamma_sb = sbm.alloc_heap(shape=(H0, shard_H1_dim), dtype=gamma.dtype, buffer=nl.sbuf, name="rmsnorm_gamma")
    gamma_reshaped = gamma.reshape_dim(dim=1, shape=[H0, shard_H1_dim]).select(dim=0, index=0)
    nisa.dma_copy(dst=gamma_sb, src=gamma_reshaped, dge_mode=_DGE_MODE_NONE)

    # Allocate eps and matmul reduction constant
    eps_sb = sbm.alloc_heap(shape=(H0, 1), dtype=inter_dtype, buffer=nl.sbuf, name="rmsnorm_eps")
    nisa.memset(eps_sb, value=eps)

    matmul_reduction_const = sbm.alloc_heap(
        shape=(H0, H0), dtype=inter_dtype, buffer=nl.sbuf, name="rmsnorm_mm_reduced_const"
    )
    nisa.memset(matmul_reduction_const, value=1.0)

    square_buf = sbm.alloc_heap(shape=(H0, T, H1), dtype=inter_dtype, buffer=nl.sbuf, name="rmsnorm_ht_square_buf")
    reduced_sq = sbm.alloc_heap(shape=(H0, T), dtype=inter_dtype, buffer=nl.sbuf, name="rmsnorm_ht_reduced_sq")
    gamma_mult_buf = sbm.alloc_heap(
        shape=(H0, T, shard_H1_dim), dtype=inter_dtype, buffer=nl.sbuf, name="rmsnorm_ht_gamma_mult"
    )
    num_allocs = 7

    input_sb_view_tile = input_sb.slice(dim=1, start=0, end=T)
    gamma_sb_view_tile = gamma_sb.expand_dim(dim=1).broadcast(dim=1, size=T)
    output_sb_view_tile = output.slice(dim=1, start=0, end=T)

    tile_sq = square_buf.slice(dim=1, start=0, end=T)
    tile_red = reduced_sq.slice(dim=1, start=0, end=T)
    tile_gamma_mult = gamma_mult_buf.slice(dim=1, start=0, end=T)

    # --- Step 1: Compute x^2 [H0, T, H1] ---
    nisa.activation(tile_sq, op=nl.square, data=input_sb_view_tile)

    # --- Step 2: Reduce along H1 (free dim): [H0, T, H1] → [H0, T] ---
    nisa.tensor_reduce(tile_red, nl.add, tile_sq, axis=2)

    # --- Step 3: Gamma multiply on this core's H-shard, ahead of the norm factor ---
    input_shard_tile = input_sb_view_tile.slice(dim=2, start=shard_id * shard_H1_dim, end=(shard_id + 1) * shard_H1_dim)
    nisa.tensor_tensor(
        tile_gamma_mult,
        input_shard_tile,
        gamma_sb_view_tile,
        nl.multiply,
    )

    # --- Step 4: Reduce across H0 (partition dim) via matmul ---
    # ones[H0,H0] @ reduced[H0,T] → [H0,T]
    final_reduced = nl.ndarray((H0, T), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(
        stationary=matmul_reduction_const,
        moving=tile_red,
        dst=final_reduced,
    )

    # --- Step 5: Normalization factor: 1/sqrt(mean(x^2) + eps) ---
    nisa.activation(
        tile_red,
        op=nl.rsqrt,
        data=final_reduced[...],
        scale=hidden_scale,
        bias=eps_sb,
    )

    # --- Step 6: Final multiply: gamma_mult * norm_factor → output [H0, T, shard_H1] ---
    reduced_view = tile_red.expand_dim(dim=2).broadcast(dim=2, size=shard_H1_dim)
    nisa.tensor_tensor(
        output_sb_view_tile,
        tile_gamma_mult,
        reduced_view,
        nl.multiply,
    )

    for _ in range(num_allocs):
        sbm.pop_heap()

    sbm.close_scope()

    return output
