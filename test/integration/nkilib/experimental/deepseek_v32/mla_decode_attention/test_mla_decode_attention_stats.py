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

"""
Integration tests for the MLA decode attention core's softmax-stats output over indexer-selected keys.

Each test is one rank of a split latent cache that attends the selected keys it holds. GLM-5.3 shapes: kv_lora_rank
512, qk_rope_dim 64, up to 64 heads. The query ignores latent dims 478..511. Dims 480..511 tag each selected key's
1/32 segment of the selection, so a dropped key tile shows. Dim 479 marks the last kept position and dim 478 the
first masked one, so a causal bound off by one shows either way. Masked rows are large, so a leaking mask shows too,
and with a zero query every kept key weighs exactly 1, so the sum counts the kept keys and a dropped key shows. The
reference is the kernel's torch reference, which computes this mode in float64.
"""

from typing import Any

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.experimental.deepseek_v32.mla_decode_attention import (
    P_MAX,
    build_prior_index,
    mla_decode_attention,
    mla_decode_attention_torch_ref,
)

from test.integration.nkilib.experimental.deepseek_v32.mla_decode_attention.test_mla_decode_attention import (
    _to_key_tiles,
)
from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.comparators import maxAllClose
from test.utils.negative_test_helpers import assert_negative_test_case
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_KV_LORA_RANK = 512
_QK_ROPE_DIM = 64
_SOFTMAX_SCALE = float(256**-0.5)
_BLOCK_SIZE = 64
_N_SEGMENTS = 32
_TAG_DIM = _KV_LORA_RANK - _N_SEGMENTS
"""First latent dim of the segment tags."""
_TAG = 8.0
_MARK_KEPT_DIM = _TAG_DIM - 1
"""Latent dim that marks the last kept position, bound - 1, with half the kept count."""
_MARK_MASKED_DIM = _TAG_DIM - 2
"""Latent dim that marks the first masked position, bound, the same way."""
_SENTINEL = 1 << 20
"""Position the caller pads an unfilled selection slot with: never below a bound, so always masked."""

_MAX_ATOL = 1e-3
"""Scores are bf16 products summed in fp32, about 1e-5 off."""
_SUM_RTOL = 4e-3
"""The sum may add bf16-rounded weights, so it is within 2^-8 of the exact sum."""
_COUNT_ATOL = 0.25
"""With a zero query every kept key weighs 1, so the sum is the kept count, an integer."""
_EMPTY_MAX = -30000.0
"""A token whose keys are all masked has a max of at most this, so its merge weight underflows to 0."""


def _stats_call(
    q_absorbed,
    q_pe,
    kv_cache,
    kv_row_cur,
    gather_indices,
    block_table,
    positions,
    softmax_scale,
    out_absorb_w=None,
    o_proj_w=None,
):
    """Stages the queries into SBUF feature-major and builds the prior index, then runs one softmax-stats rank."""

    n_latent_tiles, n_tokens, n_heads = q_absorbed.shape[0] // P_MAX, q_absorbed.shape[1], q_absorbed.shape[2]
    q_absorbed_sbuf = nl.ndarray((P_MAX, n_latent_tiles, n_tokens, n_heads), dtype=q_absorbed.dtype, buffer=nl.sbuf)
    for latent_tile in range(n_latent_tiles):
        nisa.dma_copy(
            dst=q_absorbed_sbuf[0:P_MAX, latent_tile, 0:n_tokens, 0:n_heads],
            src=q_absorbed[latent_tile * P_MAX : (latent_tile + 1) * P_MAX, 0:n_tokens, 0:n_heads],
        )
    qk_rope_dim = q_pe.shape[0]
    q_pe_sbuf = nl.ndarray((P_MAX, n_tokens, n_heads), dtype=q_pe.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_pe_sbuf[0:qk_rope_dim, 0:n_tokens, 0:n_heads], src=q_pe[0:qk_rope_dim, 0:n_tokens, 0:n_heads])

    prior = build_prior_index(gather_indices, block_table, kv_cache)
    return mla_decode_attention(
        q_absorbed_sbuf,
        q_pe_sbuf,
        kv_cache,
        kv_row_cur,
        prior.rows,
        prior.key_pos,
        prior.rows_natural,
        positions,
        out_absorb_w,
        o_proj_w,
        gather_indices.shape[1],
        softmax_scale,
        softmax_stats=True,
    )


@nki.jit
def mla_decode_attention_stats_staged(
    q_absorbed: nl.NkiTensor,
    q_pe: nl.NkiTensor,
    kv_cache: nl.NkiTensor,
    gather_indices: nl.NkiTensor,
    block_table: nl.NkiTensor,
    positions: nl.NkiTensor,
    softmax_scale: float,
):
    """One softmax-stats rank over the selected keys it holds."""
    return _stats_call(q_absorbed, q_pe, kv_cache, None, gather_indices, block_table, positions, softmax_scale)


@nki.jit
def mla_decode_attention_stats_with_current_row(
    q_absorbed: nl.NkiTensor,
    q_pe: nl.NkiTensor,
    kv_cache: nl.NkiTensor,
    kv_row_cur: nl.NkiTensor,
    gather_indices: nl.NkiTensor,
    block_table: nl.NkiTensor,
    positions: nl.NkiTensor,
    softmax_scale: float,
):
    """A softmax-stats call that also passes ``kv_row_cur``, which the kernel must reject."""
    return _stats_call(q_absorbed, q_pe, kv_cache, kv_row_cur, gather_indices, block_table, positions, softmax_scale)


@nki.jit
def mla_decode_attention_stats_with_weights(
    q_absorbed: nl.NkiTensor,
    q_pe: nl.NkiTensor,
    kv_cache: nl.NkiTensor,
    gather_indices: nl.NkiTensor,
    block_table: nl.NkiTensor,
    positions: nl.NkiTensor,
    out_absorb_w: nl.NkiTensor | None,
    o_proj_w: nl.NkiTensor | None,
    softmax_scale: float,
):
    """A softmax-stats call that also passes an out-projection weight, which the kernel must reject."""
    return _stats_call(
        q_absorbed, q_pe, kv_cache, None, gather_indices, block_table, positions, softmax_scale, out_absorb_w, o_proj_w
    )


def _resolve_rows(gather_indices, block_table, kv_cache):
    """Each selected position's flat cache row, clamped as ``build_prior_index`` clamps it."""

    block_size, n_cache_rows = kv_cache.shape[2], kv_cache.shape[0] * kv_cache.shape[2]
    selected = gather_indices.to(torch.int64)
    logical_block = torch.clamp(selected // block_size, 0, block_table.shape[1] - 1)
    physical_block = torch.gather(block_table.to(torch.int64), 1, logical_block)
    return torch.clamp(physical_block * block_size + selected % block_size, 0, n_cache_rows - 1)


def mla_decode_attention_stats_staged_torch_ref(
    q_absorbed, q_pe, kv_cache, gather_indices, block_table, positions, softmax_scale
) -> dict[str, torch.Tensor]:
    """Oracle for ``mla_decode_attention_stats_staged``: resolves the prior index, then runs the kernel's ref."""

    n_tokens, n_prior = gather_indices.shape
    n_prior_tiles = (n_prior + P_MAX - 1) // P_MAX
    prior_rows = _to_key_tiles(_resolve_rows(gather_indices, block_table, kv_cache).to(torch.int32), n_prior_tiles)
    prior_key_pos = _to_key_tiles(gather_indices.to(torch.float32), n_prior_tiles)
    n_latent_tiles = q_absorbed.shape[0] // P_MAX
    q_absorbed_sbuf = q_absorbed.reshape(n_latent_tiles, P_MAX, n_tokens, -1).permute(1, 0, 2, 3).contiguous()
    return mla_decode_attention_torch_ref(
        q_absorbed_sbuf,
        q_pe,
        kv_cache,
        None,
        prior_rows,
        prior_key_pos,
        prior_rows,
        positions,
        None,
        None,
        n_prior,
        softmax_scale,
        softmax_stats=True,
    )


def _default_bounds(n_tokens: int, capacity: int) -> list[int]:
    """Bounds from the whole capacity down to a ragged quarter of it, so the mask runs at several densities."""
    return [capacity - ((token % 4) * capacity) // 4 - token // 4 for token in range(n_tokens)]


def _stats_inputs(
    n_tokens: int,
    n_heads: int,
    n_prior: int,
    bounds=None,
    zero_query: bool = False,
    n_pad: int = 0,
    seed: int = 7,
) -> dict[str, Any]:
    """
    One rank's queries, paged cache and unsorted selection. Every token selects ``n_prior`` distinct positions below
    its capacity, including the positions either side of its bound, plus ``n_pad`` sentinel slots.
    """

    rng = np.random.default_rng(seed)
    kv_row_dim = _QK_ROPE_DIM + _KV_LORA_RANK
    capacity = max(2 * n_prior, 4 * _BLOCK_SIZE)
    capacity = -(-capacity // _BLOCK_SIZE) * _BLOCK_SIZE
    # One more block per sequence, where the sentinel slots resolve, so they never alias a selected row.
    max_blocks_per_seq = capacity // _BLOCK_SIZE + 1
    n_blocks = n_tokens * max_blocks_per_seq + 3
    block_table = rng.permutation(n_blocks)[0 : n_tokens * max_blocks_per_seq].astype(np.int32)
    block_table = block_table.reshape(n_tokens, max_blocks_per_seq)

    if bounds is None:
        bounds = _default_bounds(n_tokens, capacity)
    positions = np.array(bounds, dtype=np.int32)

    q_absorbed = rng.standard_normal((_KV_LORA_RANK, n_tokens, n_heads), dtype=np.float32)
    q_absorbed[_MARK_MASKED_DIM:] = 0.0
    q_pe = rng.standard_normal((_QK_ROPE_DIM, n_tokens, n_heads), dtype=np.float32)
    if zero_query:
        q_absorbed[:] = 0.0
        q_pe[:] = 0.0

    cache = rng.standard_normal((n_blocks * _BLOCK_SIZE, kv_row_dim), dtype=np.float32)
    cache[:, _QK_ROPE_DIM + _MARK_MASKED_DIM :] = 0.0
    gather_indices = np.empty((n_tokens, n_prior), dtype=np.int32)
    n_real = n_prior - n_pad
    for token in range(n_tokens):
        bound = int(positions[token])
        edges = [p for p in (bound - 1, bound) if 0 <= p < capacity][0:n_real]
        rest = rng.choice(np.setdiff1d(np.arange(capacity), edges), size=n_real - len(edges), replace=False)
        selection = np.concatenate([np.array(edges, dtype=np.int64), rest, np.full(n_pad, _SENTINEL)])
        rng.shuffle(selection)
        gather_indices[token] = selection

        logical_block = np.minimum(selection // _BLOCK_SIZE, max_blocks_per_seq - 1)
        rows = block_table[token, logical_block] * _BLOCK_SIZE + selection % _BLOCK_SIZE
        real = selection < capacity
        key = np.arange(n_prior)
        cache[rows[real], _QK_ROPE_DIM + _TAG_DIM + key[real] * _N_SEGMENTS // n_prior] = _TAG
        n_kept = int((selection < bound).sum())
        for position, dim in ((bound - 1, _MARK_KEPT_DIM), (bound, _MARK_MASKED_DIM)):
            if 0 <= position < capacity and position in selection:
                cache[rows[np.flatnonzero(selection == position)[0]], _QK_ROPE_DIM + dim] = max(n_kept, 2) / 2
        cache[rows[real & (selection >= bound)]] *= 8.0

    return {
        "q_absorbed": q_absorbed.astype(ml_dtypes.bfloat16),
        "q_pe": q_pe.astype(ml_dtypes.bfloat16),
        "kv_cache": cache.astype(ml_dtypes.bfloat16).reshape(n_blocks, 1, _BLOCK_SIZE, kv_row_dim),
        "gather_indices": gather_indices,
        "block_table": block_table,
        "positions": positions,
        "softmax_scale": _SOFTMAX_SCALE,
    }


def _close(actual, expected, rtol, atol, mode, logfile) -> bool:
    return actual.size == 0 or maxAllClose(
        actual, expected, rtol=rtol, atol=atol, mode=mode, verbose=1, logfile=logfile
    )


def _stats_comparator(inputs: dict[str, Any], zero_query: bool):
    """
    Each attended token's latent as the default check does, its tags and marks per element, the stats max and sum
    per element (the sum exactly as a count under a zero query), and empty tokens by the merge contract.
    """

    kept_count = (inputs["gather_indices"] < inputs["positions"][:, None]).sum(axis=1)
    live = kept_count > 0

    def comparator(golden, output_tensors):
        ref_latent, ref_stats = (np.asarray(golden[name], dtype=np.float32) for name in ("output_0", "output_1"))

        class LatentValidator(CustomValidator):
            def validate(self, inference_output):
                latent = np.frombuffer(inference_output, dtype=np.float32).reshape(ref_latent.shape)
                close = []
                for token in np.flatnonzero(live):
                    self._print_with_log(f"latent_out token {token}: all dims, then tags and marks per element")
                    close.append(_close(latent[token], ref_latent[token], 2e-2, 2e-3, "max", self.logfile))
                    marks = slice(_MARK_MASKED_DIM, _KV_LORA_RANK)
                    close.append(
                        _close(latent[token, :, marks], ref_latent[token, :, marks], 2e-2, 1e-3, "py", self.logfile)
                    )
                return all(close) and bool(np.isfinite(latent).all())

        class StatsValidator(CustomValidator):
            def validate(self, inference_output):
                stats = np.frombuffer(inference_output, dtype=np.float32).reshape(ref_stats.shape)
                self._print_with_log("stats max, per element:")
                max_close = _close(stats[0][live], ref_stats[0][live], 0.0, _MAX_ATOL, "py", self.logfile)
                self._print_with_log("stats sum, per element:")
                sum_close = _close(stats[1][live], ref_stats[1][live], _SUM_RTOL, 0.0, "py", self.logfile)
                count_ok = True
                if zero_query:
                    expected = np.broadcast_to(kept_count[:, None], stats[1].shape)[live].astype(np.float32)
                    self._print_with_log("stats sum under a zero query, the kept count:")
                    count_ok = _close(stats[1][live], expected, 0.0, _COUNT_ATOL, "py", self.logfile)
                empty = stats[:, ~live]
                empty_ok = bool((empty[0] <= _EMPTY_MAX).all() and np.isfinite(empty[1]).all())
                self._print_with_log(f"empty tokens drop out of the merge: {empty_ok}")
                return max_close and sum_close and count_ok and empty_ok

        return {
            "output_0": CustomValidatorWithOutputTensorData(LatentValidator, output_tensors["output_0"]),
            "output_1": CustomValidatorWithOutputTensorData(StatsValidator, output_tensors["output_1"]),
        }

    return comparator


def _run_stats(test_manager, platform_target, inputs, zero_query=False, lnc=1):
    n_tokens, n_heads = inputs["q_absorbed"].shape[1], inputs["q_absorbed"].shape[2]
    UnitTestFramework(
        test_manager=test_manager,
        torch_ref=torch_ref_wrapper(mla_decode_attention_stats_staged_torch_ref),
        kernel_entry=mla_decode_attention_stats_staged,
        kernel_input_generator=lambda test_config: inputs,
        output_tensor_descriptor=lambda kernel_input: {
            "output_0": np.zeros((n_tokens, n_heads, _KV_LORA_RANK), dtype=np.float32),
            "output_1": np.zeros((2, n_tokens, n_heads), dtype=np.float32),
        },
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
        custom_comparator=_stats_comparator(inputs, zero_query),
    )


# (n_tokens, n_heads, n_prior, n_pad): a split rank's selected keys. Under G = 64 a rank holds 32 of DSA's 2048 on
# average, so a rank's capacity is a few tiles at most; 2048 is the whole selection on one rank.
STATS_PARAMS = [
    pytest.param(1, 1, 128, 0, id="stats_h1_k128_t1", marks=pytest.mark.fast),
    pytest.param(4, 2, 208, 16, id="stats_h2_k208_t4_ragged_pad", marks=pytest.mark.fast),
    pytest.param(2, 4, 48, 8, id="stats_h4_k48_t2_part_tile", marks=pytest.mark.fast),
    pytest.param(6, 8, 256, 0, id="stats_h8_k256_t6"),
    pytest.param(1, 64, 64, 16, id="stats_h64_k64_t1_pad"),
    pytest.param(2, 64, 128, 0, id="stats_h64_k128_t2"),
    pytest.param(1, 64, 2048, 0, id="stats_h64_k2048_t1"),
    # Counts off the 16-row multiple the DMA transpose takes, so a ragged last tile transposes on the PE: 51 is the
    # most a rank held of the real picks at G = 64, and 129 is one key past a whole tile.
    pytest.param(2, 64, 51, 5, id="stats_h64_k51_t2_pad"),
    pytest.param(1, 64, 129, 0, id="stats_h64_k129_t1"),
    pytest.param(2, 8, 200, 7, id="stats_h8_k200_t2_ragged_pad"),
    # Above 32 heads a softmax group shrinks, so eight tokens of 64 heads are four groups of two.
    pytest.param(8, 64, 64, 8, id="stats_h64_k64_t8_pad"),
    pytest.param(8, 64, 51, 5, id="stats_h64_k51_t8_pad"),
    pytest.param(8, 64, 2048, 0, id="stats_h64_k2048_t8"),
    pytest.param(5, 48, 336, 16, id="stats_h48_k336_t5_ragged_pad"),
]

# Edge bounds: no key kept, one kept, either side of a tile boundary, all kept.
EDGE_PARAMS = [
    pytest.param(6, 2, 256, (0, 1, 127, 128, 129, _SENTINEL), id="stats_h2_k256_t6_edges"),
    pytest.param(2, 64, 128, (0, 300), id="stats_h64_k128_t2_empty"),
    # One selected key: masked for the first token, kept for the second.
    pytest.param(2, 64, 1, (0, 300), id="stats_h64_k1_t2_one_key"),
]

# A zero query: every kept key weighs exactly 1, so the sum is the kept count and one dropped key moves it by 1.
COUNT_PARAMS = [
    pytest.param(3, 4, 2048, 64, id="stats_h4_k2048_t3_count"),
    pytest.param(2, 64, 208, 16, id="stats_h64_k208_t2_count"),
    pytest.param(2, 64, 51, 3, id="stats_h64_k51_t2_count"),
    pytest.param(2, 16, 383, 0, id="stats_h16_k383_t2_count"),
    pytest.param(8, 64, 2048, 128, id="stats_h64_k2048_t8_count"),
    pytest.param(8, 64, 33, 2, id="stats_h64_k33_t8_count"),
]


class TestMlaDecodeAttentionStats:
    """One rank of a split latent cache over indexer-selected keys: the latent partial and its softmax statistics."""

    @pytest.mark.parametrize("n_tokens, n_heads, n_prior, n_pad", STATS_PARAMS)
    def test_mla_decode_attention_stats(
        self, test_manager: Orchestrator, platform_target: Platforms, n_tokens, n_heads, n_prior, n_pad
    ):
        _run_stats(test_manager, platform_target, _stats_inputs(n_tokens, n_heads, n_prior, n_pad=n_pad))

    @pytest.mark.parametrize("n_tokens, n_heads, n_prior, bounds", EDGE_PARAMS)
    def test_mla_decode_attention_stats_edges(
        self, test_manager: Orchestrator, platform_target: Platforms, n_tokens, n_heads, n_prior, bounds
    ):
        _run_stats(test_manager, platform_target, _stats_inputs(n_tokens, n_heads, n_prior, bounds=bounds))

    @pytest.mark.parametrize("n_tokens, n_heads, n_prior, n_pad", COUNT_PARAMS)
    def test_mla_decode_attention_stats_count(
        self, test_manager: Orchestrator, platform_target: Platforms, n_tokens, n_heads, n_prior, n_pad
    ):
        inputs = _stats_inputs(n_tokens, n_heads, n_prior, zero_query=True, n_pad=n_pad)
        _run_stats(test_manager, platform_target, inputs, zero_query=True)

    @pytest.mark.fast
    def test_mla_decode_attention_stats_rejects_current_row(
        self, test_manager: Orchestrator, platform_target: Platforms
    ):
        """A softmax-stats call scores the selected keys only, so passing ``kv_row_cur`` fails validation."""
        inputs = _stats_inputs(2, 4, 48)
        kv_row_dim = inputs["kv_cache"].shape[3]
        inputs["kv_row_cur"] = np.ones((2, kv_row_dim), dtype=ml_dtypes.bfloat16)
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=mla_decode_attention_stats_with_current_row,
            kernel_input_generator=lambda test_config: inputs,
            trace_only=True,
        )
        with assert_negative_test_case(True, "kv_row_cur and weights must be None with softmax_stats"):
            framework.run_test(
                test_config=None, compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target)
            )

    @pytest.mark.fast
    @pytest.mark.parametrize("weight", ["out_absorb_w", "o_proj_w"])
    def test_mla_decode_attention_stats_rejects_weights(
        self, test_manager: Orchestrator, platform_target: Platforms, weight
    ):
        """A softmax-stats call ends before the out-absorb, so passing either weight fails validation."""
        inputs = _stats_inputs(2, 4, 48)
        weight_shapes = {"out_absorb_w": (4, 128, _KV_LORA_RANK), "o_proj_w": (4 * 128, 256)}
        for name, shape in weight_shapes.items():
            inputs[name] = np.ones(shape, dtype=ml_dtypes.bfloat16) if name == weight else None
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=mla_decode_attention_stats_with_weights,
            kernel_input_generator=lambda test_config: inputs,
            trace_only=True,
        )
        with assert_negative_test_case(True, "kv_row_cur and weights must be None with softmax_stats"):
            framework.run_test(
                test_config=None, compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target)
            )
