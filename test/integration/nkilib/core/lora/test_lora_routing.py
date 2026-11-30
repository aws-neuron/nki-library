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

"""Tests for per-token multi-LoRA routing (core/lora/lora_routing._lora_per_token_delta).

Each token's delta must equal x[t] @ A[a_t] @ B[a_t] for its own adapter a_t, with A/B read from
the per-slot tensors by adapter id. Covers mixed adapters incl. the zero base slot, a partial last
128-row input tile, a B column window (fused / LNC-sharded B), and output widths spanning several
512-column step-2 tiles with a partial last tile (incl. more than one PSUM group), and a token
count below the batch the ids were drawn for. Both source layouts (X and X^T) are covered with
multi-tile and tail feature sizes, since the full input tiles use a row-blocked feature order, plus
an SBUF-resident X^T source (natural order) with an SBUF delta destination; at LNC=1 and LNC=2,
for both the slot path (4 slots) and the per-token path (12 slots), incl. a rank above 128.

``_lora_per_token_delta_blocks`` (more than 128 tokens) is checked against the same reference for
one and several chunks of 128-token blocks, packed and unpacked slots, all three source layouts and
the per-token path.
"""

import functools

import neuron_dtypes as dt
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.core.lora.lora_parameters import LoRAProjection, LoRAWeights
from nkilib.core.lora.lora_routing import _lora_per_token_delta, _lora_per_token_delta_blocks

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

RANK = 32


def _make_kernel(win_col0, win_out, transposed, sbuf_io):
    @nki.jit
    def _k(source, a1_slots, b1_slots, a2_slots, b2_slots, adapter_ids):
        num_tokens = source.shape[1] if transposed else source.shape[0]
        feat = a1_slots.shape[1]
        row = b1_slots.shape[2]
        out1 = nl.ndarray((num_tokens, row), dtype=nl.float32, buffer=nl.shared_hbm)
        out2 = nl.ndarray((num_tokens, win_out), dtype=nl.float32, buffer=nl.shared_hbm)
        src = source
        dst1 = out1
        if sbuf_io:
            # X^T already resident in SBUF (natural feature order) and an SBUF delta for out1.
            src = []
            for f0 in range(0, feat, 128):
                f_size = min(128, feat - f0)
                t = nl.ndarray((f_size, num_tokens), dtype=source.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=source[f0 : f0 + f_size, 0:num_tokens])
                src.append(t)
            dst1 = nl.ndarray((num_tokens, row), dtype=nl.float32, buffer=nl.sbuf)
        _lora_per_token_delta(
            num_tokens,
            src,
            feat,
            [
                LoRAProjection(LoRAWeights(a1_slots, b1_slots), dst1, row),
                LoRAProjection(LoRAWeights(a2_slots, b2_slots), out2, win_out, win_col0),
            ],
            source.dtype,
            adapter_ids,
            source_is_transposed=transposed,
        )
        if sbuf_io:
            nisa.dma_copy(dst=out1[0:num_tokens, 0:row], src=dst1[0:num_tokens, 0:row])
        return out1, out2

    return _k


def _make_ref(kernel_fn, win_col0, win_out, transposed):
    @functools.wraps(kernel_fn)
    def _ref(**kw):
        src = kw["source"].float()
        if transposed:
            src = src.T
        a1, b1 = kw["a1_slots"].float(), kw["b1_slots"].float()
        a2, b2 = kw["a2_slots"].float(), kw["b2_slots"].float()
        ids = kw["adapter_ids"].reshape(-1).long()
        out1 = torch.stack([(src[t] @ a1[ids[t]]) @ b1[ids[t]] for t in range(src.shape[0])])
        out2 = torch.stack(
            [((src[t] @ a2[ids[t]]) @ b2[ids[t]])[win_col0 : win_col0 + win_out] for t in range(src.shape[0])]
        )
        return {"out1": out1, "out2": out2}

    return _ref


# feat, out, tokens, transposed, sbuf_io, num_slots, rank
ROUTING_CASES = [
    # slot path: num_slots - 1 <= tokens
    (256, 128, 8, False, False, 4, RANK),
    (192, 128, 8, False, False, 4, RANK),
    (256, 1152, 8, False, False, 4, RANK),
    (128, 2304, 3, False, False, 4, RANK),
    (512, 128, 8, True, False, 4, RANK),
    (448, 256, 5, True, False, 4, RANK),
    (448, 1152, 8, True, True, 4, RANK),
    (128, 256, 8, True, True, 4, RANK),
    # rank > 128: equal rank tiles (160 -> 2 x 80, 256 -> 2 x 128) for masks, partials and B;
    # 131 does not split evenly -> 128-row tile + 3-row remainder
    (256, 256, 8, False, False, 4, 160),
    (448, 256, 8, True, True, 4, 160),
    (256, 256, 8, False, False, 4, 256),
    (256, 256, 8, False, False, 4, 131),
    # Packed slot path: 128 // rank slots per matmul (rank 64 -> 2, rank 32 -> 4); the last pack may be
    # partial (3 non-base slots at rank 64, 6 at rank 32).
    (256, 1152, 8, False, False, 4, 64),
    (448, 1152, 8, True, True, 7, 64),
    (256, 2304, 8, False, False, 7, 64),
    (256, 256, 8, False, False, 7, 32),
    # per-token path: more non-base slots than tokens
    (256, 128, 8, False, False, 12, RANK),
    (128, 2304, 3, False, False, 12, RANK),
    (448, 1152, 8, True, True, 12, RANK),
    (256, 256, 8, False, False, 12, 160),
    (448, 1152, 8, True, True, 12, 256),
    (256, 256, 8, False, False, 12, 131),
]

# Cells marked fast; the other cells run in the full suite only.
# Keyed by test id without the platform: the case values, then lnc.
_FAST_CELLS = {
    "192-128-8-False-False-4-32-2",
    "256-128-8-False-False-12-32-1",
    "256-256-8-False-False-4-131-1",
    "448-1152-8-True-True-12-32-1",
    "448-1152-8-True-True-4-32-1",
    "448-256-5-True-False-4-32-1",
    "256-1152-8-False-False-4-64-1",
}


def _cells(cases: list[tuple]) -> list:
    """Each case at lnc 1 and 2, fast-marked when its id is in _FAST_CELLS."""
    params = []
    for case in cases:
        for lnc in (1, 2):
            cell_id = "-".join(map(str, (*case, lnc)))
            fast = cell_id in _FAST_CELLS
            params.append(pytest.param(*case, lnc, marks=pytest.mark.fast) if fast else pytest.param(*case, lnc))
    return params


@pytest.mark.platforms(exclude=[Platforms.TRN1])
@pytest.mark.parametrize("feat, out, tokens, transposed, sbuf_io, num_slots, rank, lnc", _cells(ROUTING_CASES))
def test_lora_per_token_delta(
    test_manager: Orchestrator, platform_target: Platforms, lnc, feat, out, tokens, transposed, sbuf_io, num_slots, rank
):
    # Window = right half of B: 64 cols for out=128; 576 = 512 + 64 for out=1152.
    # out=2304 spans 4.5 512-col tiles -> two PSUM groups.
    win_col0 = win_out = out // 2
    np.random.seed(42)
    rng = np.random.default_rng(1)

    def _rand(shape, scale):
        return rng.standard_normal(shape).astype(np.float32) * scale

    def _slots(shape, scale):
        w = _rand(shape, scale)
        w[0] = 0.0  # slot 0 = zero base
        return w

    def _bf16(t):
        return dt.static_cast(t.astype(np.float32), nl.bfloat16)

    # Mixed per-token adapters, unsorted, incl. the base slot, repeats and the highest slot.
    h = num_slots - 1
    ids = [2, 0, 3, 1, 2, 3, 0, 1] if num_slots <= 4 else [h, 0, h - 2, 1, 2, h, 0, 5]
    adapter_ids = np.array(ids, dtype=np.int32)[:tokens].reshape(tokens, 1)
    kernel_input = {
        "source": _bf16(_rand((feat, tokens) if transposed else (tokens, feat), 0.1)),
        "a1_slots": _bf16(_slots((num_slots, feat, rank), 0.02)),
        "b1_slots": _bf16(_slots((num_slots, rank, out), 0.02)),
        "a2_slots": _bf16(_slots((num_slots, feat, rank), 0.02)),
        "b2_slots": _bf16(_slots((num_slots, rank, out), 0.02)),
        "adapter_ids": adapter_ids,
    }
    kernel_fn = _make_kernel(win_col0, win_out, transposed, sbuf_io)
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=kernel_fn,
        torch_ref=torch_ref_wrapper(_make_ref(kernel_fn, win_col0, win_out, transposed)),
        kernel_input_generator=lambda _: kernel_input,
        output_tensor_descriptor=lambda ki: {
            "out1": np.zeros((tokens, out), dtype=np.float32),
            "out2": np.zeros((tokens, win_out), dtype=np.float32),
        },
        check_unused_params=True,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
        rtol=2e-2,
        atol=2e-2,
    )


def _make_blocks_kernel(win_col0, win_out, transposed, sbuf_io):
    @nki.jit
    def _k(source, a1_slots, b1_slots, a2_slots, b2_slots, adapter_ids):
        num_tokens = source.shape[1] if transposed else source.shape[0]
        feat = a1_slots.shape[1]
        row = b1_slots.shape[2]
        out1 = nl.ndarray((num_tokens, row), dtype=nl.float32, buffer=nl.shared_hbm)
        out2 = nl.ndarray((num_tokens, win_out), dtype=nl.float32, buffer=nl.shared_hbm)
        src = source
        if sbuf_io:
            src = []
            for f0 in range(0, feat, 128):
                f_size = min(128, feat - f0)
                t = nl.ndarray((f_size, num_tokens), dtype=source.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=t, src=source[f0 : f0 + f_size, 0:num_tokens])
                src.append(t)
        # SBUF deltas per 128-token block, copied to the outputs after the call.
        blocks = [(t0, min(128, num_tokens - t0)) for t0 in range(0, num_tokens, 128)]
        dsts = [
            (
                nl.ndarray((size, row), dtype=nl.float32, buffer=nl.sbuf),
                nl.ndarray((size, win_out), dtype=nl.float32, buffer=nl.sbuf),
            )
            for _, size in blocks
        ]
        _lora_per_token_delta_blocks(
            num_tokens,
            src,
            feat,
            [
                [
                    LoRAProjection(LoRAWeights(a1_slots, b1_slots), dst1, row),
                    LoRAProjection(LoRAWeights(a2_slots, b2_slots), dst2, win_out, win_col0),
                ]
                for dst1, dst2 in dsts
            ],
            source.dtype,
            adapter_ids,
            source_is_transposed=transposed,
        )
        for block_idx, (t0, size) in enumerate(blocks):
            dst1, dst2 = dsts[block_idx]
            nisa.dma_copy(dst=out1[t0 : t0 + size, 0:row], src=dst1[0:size, 0:row])
            nisa.dma_copy(dst=out2[t0 : t0 + size, 0:win_out], src=dst2[0:size, 0:win_out])
        return out1, out2

    return _k


# feat, out, tokens, transposed, sbuf_io, num_slots, rank
BLOCK_CASES = [
    # one chunk: packed (rank 64, partial last pack) and unpacked (rank 16) slots, 3 PSUM groups
    (256, 1152, 300, False, False, 7, 64),
    (448, 256, 200, True, True, 5, 16),
    (256, 256, 512, True, False, 5, 32),
    # several chunks (32 non-base slots at rank 160 exceed one chunk's SBUF budget per block)
    (128, 128, 300, False, False, 33, 160),
    (128, 128, 300, True, False, 33, 160),
    (128, 128, 300, True, True, 33, 160),
    # per-token path, block by block: more non-base slots than tokens
    (128, 128, 136, False, False, 140, 16),
]
_FAST_BLOCK_CELLS = {
    "448-256-200-True-True-5-16-1",
    "128-128-300-True-True-33-160-2",
}


@pytest.mark.platforms(exclude=[Platforms.TRN1])
@pytest.mark.parametrize(
    "feat, out, tokens, transposed, sbuf_io, num_slots, rank, lnc",
    [
        pytest.param(*case, lnc, marks=pytest.mark.fast)
        if "-".join(map(str, (*case, lnc))) in _FAST_BLOCK_CELLS
        else pytest.param(*case, lnc)
        for case in BLOCK_CASES
        for lnc in (1, 2)
    ],
)
def test_lora_per_token_delta_blocks(
    test_manager: Orchestrator, platform_target: Platforms, lnc, feat, out, tokens, transposed, sbuf_io, num_slots, rank
):
    win_col0 = win_out = out // 2
    np.random.seed(42)
    rng = np.random.default_rng(2)

    def _slots(shape, scale):
        w = rng.standard_normal(shape).astype(np.float32) * scale
        w[0] = 0.0  # slot 0 = zero base
        return w

    def _bf16(t):
        return dt.static_cast(t.astype(np.float32), nl.bfloat16)

    # Every slot, incl. the base slot, in a mixed order that differs between blocks.
    adapter_ids = np.array([(7 * t + 3) % num_slots for t in range(tokens)], dtype=np.int32).reshape(tokens, 1)
    src_shape = (feat, tokens) if transposed else (tokens, feat)
    kernel_input = {
        "source": _bf16(rng.standard_normal(src_shape).astype(np.float32) * 0.1),
        "a1_slots": _bf16(_slots((num_slots, feat, rank), 0.02)),
        "b1_slots": _bf16(_slots((num_slots, rank, out), 0.02)),
        "a2_slots": _bf16(_slots((num_slots, feat, rank), 0.02)),
        "b2_slots": _bf16(_slots((num_slots, rank, out), 0.02)),
        "adapter_ids": adapter_ids,
    }
    kernel_fn = _make_blocks_kernel(win_col0, win_out, transposed, sbuf_io)
    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=kernel_fn,
        torch_ref=torch_ref_wrapper(_make_ref(kernel_fn, win_col0, win_out, transposed)),
        kernel_input_generator=lambda _: kernel_input,
        output_tensor_descriptor=lambda ki: {
            "out1": np.zeros((tokens, out), dtype=np.float32),
            "out2": np.zeros((tokens, win_out), dtype=np.float32),
        },
        check_unused_params=True,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
        rtol=2e-2,
        atol=2e-2,
    )
