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
"""Simulation tests for the block KV cache write of attention_block_tkg with fp8_packed K.

``_update_block_cache_vectorized`` is run inside a small ``@nki.jit`` kernel through
``nki.simulate`` at LNC1 and LNC2, and every byte of the K and V caches is compared with a
numpy reference. The cases cover the multi-token (S_tkg > 1) path, where two tokens of a call
can share a packed K row: pairs that start on an even or an odd slot, block crossings, pad
tokens, pair partners that are not neighbours in the token order, and more than one
128-token tile. The simulator runs instructions in program order, so these tests check which
bytes the kernel writes, not the ordering of DMAs on hardware.
"""

import importlib

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
import torch

from test.utils.common_dataclasses import Platforms
from test.utils.pytest_test_metadata import pytest_marks
from test.utils.simulation_setup import simulated_platform_target

NUM_BLOCKS, BLOCK_LEN, D_HEAD = 16, 32, 128
SKIP = 0xFFFFFFFF

# The generic kernel and the GPT-OSS copies, which carry their own cache-write code.
_KERNEL_MODULES = {
    "generic": "nkilib.experimental.transformer.attention_block_tkg",
    **{
        name: f"nkilib.models.gpt_oss.{name}.experimental.transformer.attention_block_tkg"
        for name in ("c128_giga_kernel", "c128spec_giga_kernel", "c512_giga_kernel", "draft_giga_kernel")
    },
}


def _make_kernel(module, batch, s_tkg):
    update_block_cache = importlib.import_module(module)._update_block_cache_vectorized
    bxs = batch * s_tkg

    @nki.jit
    def _kv_update_kernel(k_cache, v_cache, k_new_t, v_new, idx):
        k_sb = nl.ndarray((D_HEAD, bxs), dtype=k_new_t.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=k_sb, src=k_new_t)
        # V stays in HBM when the tokens do not fit on the partitions.
        v_tkg = v_new
        if bxs <= nl.tile_size.pmax:
            v_tkg = nl.ndarray((bxs, D_HEAD), dtype=v_new.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=v_tkg, src=v_new)
        update_block_cache(k_cache, v_cache, k_sb, v_tkg, idx, s_tkg, batch, fp8_packed=True)
        done = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.shared_hbm)
        zero = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0)
        nisa.dma_copy(dst=done, src=zero)
        return done

    return _kv_update_kernel


def _reference(k_bytes, v_bytes, k_new_fp8, v_new_fp8, slots):
    """Apply the cache writes on raw bytes: K slot s is byte (s & 1) of packed row s >> 1."""
    k_ref = k_bytes.copy().reshape(NUM_BLOCKS * BLOCK_LEN // 2, D_HEAD, 2)
    v_ref = v_bytes.copy().reshape(NUM_BLOCKS * BLOCK_LEN, D_HEAD)
    for token, slot in enumerate(slots):
        if slot == SKIP:
            continue
        k_ref[slot >> 1, :, slot & 1] = k_new_fp8[token]
        v_ref[slot] = v_new_fp8[token]
    return k_ref.reshape(-1), v_ref.reshape(-1)


def _sequences(batch, s_tkg, starts):
    """Slots of ``batch`` sequences that write ``s_tkg`` consecutive slots from each start."""
    return [start + t for start in starts[:batch] for t in range(s_tkg)]


# (name, batch, s_tkg, slots in [batch, s_tkg] row-major order)
_CASES = [
    ("b1s4_start_odd", 1, 4, [97, 98, 99, 100]),
    ("b1s4_start_even", 1, 4, [98, 99, 100, 101]),
    ("b1s3_start_odd", 1, 3, [97, 98, 99]),
    ("b1s2_start_even", 1, 2, [64, 65]),
    ("b1s2_start_odd", 1, 2, [65, 66]),
    ("b2s4", 2, 4, [97, 98, 99, 100, 161, 162, 163, 164]),
    ("b3s4_pad_sequence", 3, 4, [33, 34, 35, 36, 200, 201, 202, 203, SKIP, SKIP, SKIP, SKIP]),
    ("b1s4_block_crossing", 1, 4, [62, 63, 128, 129]),
    ("b1s4_pad_tail", 1, 4, [40, 41, SKIP, SKIP]),
    # A pair whose two slots are not neighbours in the token order (pad in between), and pairs
    # given in descending slot order.
    ("b1s4_partner_not_adjacent", 1, 4, [70, SKIP, 71, SKIP]),
    ("b2s2_descending", 2, 2, [101, 100, 9, 8]),
    # More than one 128-token tile, with a pair split across the tile boundary (tokens 127, 128).
    ("b43s3_two_tiles", 43, 3, _sequences(43, 3, [1 + 4 * b for b in range(43)])),
    # Batch-sharded at LNC2 (65 tokens per core), with a pair split across the cores (tokens 64, 65).
    ("b65s2_pair_across_cores", 65, 2, _sequences(65, 2, [4 * b for b in range(65)])),
    ("b4s1_single_token", 4, 1, [10, 43, 77, 140]),
]


def _run_case(module, batch, s_tkg, slots, lnc, seed):
    rng = np.random.default_rng(seed)
    bxs = batch * s_tkg
    k_cache = torch.from_numpy(
        rng.integers(0, 0x70, size=(NUM_BLOCKS, BLOCK_LEN // 2, D_HEAD, 2), dtype=np.uint8)
    ).view(torch.float8_e4m3fn)
    v_cache = torch.from_numpy(rng.integers(0, 0x70, size=(NUM_BLOCKS, BLOCK_LEN, D_HEAD), dtype=np.uint8)).view(
        torch.float8_e4m3fn
    )
    k_new = torch.from_numpy(rng.standard_normal((bxs, D_HEAD)).astype(np.float32) * 0.5).to(torch.bfloat16)
    v_new = torch.from_numpy(rng.integers(0, 0x70, size=(bxs, D_HEAD), dtype=np.uint8)).view(torch.float8_e4m3fn)
    idx = torch.tensor(np.array(slots, dtype=np.uint32).reshape(batch, s_tkg).astype(np.int64)).to(torch.uint32)

    k_before = k_cache.view(torch.uint8).numpy().copy()
    v_before = v_cache.view(torch.uint8).numpy().copy()
    k_new_fp8 = k_new.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    k_ref, v_ref = _reference(k_before, v_before, k_new_fp8, v_new.view(torch.uint8).numpy(), slots)

    nki.simulate(_make_kernel(module, batch, s_tkg))[lnc](k_cache, v_cache, k_new.t().contiguous(), v_new, idx)
    k_got = k_cache.view(torch.uint8).numpy().reshape(-1)
    v_got = v_cache.view(torch.uint8).numpy().reshape(-1)
    return int((k_got != k_ref).sum()), int((v_got != v_ref).sum())


@pytest_marks(["attention_block_tkg"])
@pytest.mark.fast
@pytest.mark.parametrize("lnc", [1, 2], ids=["lnc1", "lnc2"])
@pytest.mark.parametrize("batch,s_tkg,slots", [case[1:] for case in _CASES], ids=[case[0] for case in _CASES])
@pytest.mark.parametrize("kernel", list(_KERNEL_MODULES))
def test_block_kv_update_fp8_packed(kernel, batch, s_tkg, slots, lnc, platform_target: Platforms, monkeypatch):
    """Every K and V byte after the cache write matches the reference."""
    if platform_target in (Platforms.TRN1, Platforms.TRN2):
        monkeypatch.setenv("UNSAFE_FP8FNCAST", "1")
    np.random.seed(42)
    with simulated_platform_target(platform_target):
        bad_k, bad_v = _run_case(_KERNEL_MODULES[kernel], batch, s_tkg, slots, lnc, seed=42)
    assert bad_k == 0 and bad_v == 0, f"mismatched bytes: K {bad_k}, V {bad_v}"
