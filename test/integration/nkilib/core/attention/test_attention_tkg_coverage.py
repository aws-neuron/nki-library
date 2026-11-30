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
"""Simulation tests for config-gated attention_tkg paths that test_attention_tkg.py does not reach.

Covers CP softmax-stats export, DBG_TENSORS stores, LNC2 s_prior sharding with qk_swap, PV array
tiling, the swapped-PV layout and its V-DMA batching, and the active-KV append fallbacks.
"""

import math
from dataclasses import asdict
from typing import final

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.core.attention.attention_tkg import (
    AttnTKGConfig,
    TileConstants,
    attention_tkg,
    resize_cache_block_len_for_attention_tkg_kernel,
)
from nkilib.core.attention.attention_tkg_torch import attention_tkg_torch_ref
from nkilib.core.attention.gen_mask_tkg_torch import build_full_attention_mask
from nkilib.core.utils.allocator import create_auto_alloc_manager
from nkilib.core.utils.logging import Logger

from test.integration.nkilib.core.attention.test_attention_tkg import run_attention_tkg_test
from test.integration.nkilib.core.attention.test_attention_tkg_utils import (
    AttnTKGTestParams,
    gen_deterministic_active_block_table,
    generate_cache_lens,
)
from test.integration.nkilib.utils.tensor_generators import np_random_sample
from test.utils.common_dataclasses import (
    CompilerArgs,
    Platforms,
)
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# return_cp_softmax_stats config. qk_in_sb=True is required because fuse_rope=False.
_CP_BS = 1
_CP_Q_HEAD = 1
_CP_S_ACTIVE = 5
_CP_S_PRIOR = 256
_CP_D_HEAD = 128


@nki.jit
def _attn_tkg_cp_stats_wrapper(
    q,
    k_active,
    v_active,
    k_prior,
    v_prior,
    mask,
    cfg,
    dtype,
):
    """Call attention_tkg with return_cp_softmax_stats=True and return the unnormalized output.

    q and k_active arrive in the qk_in_sb HBM layout and are loaded into SBUF first.
    """
    sbm = create_auto_alloc_manager(logger=Logger("SBM"))
    sbm.open_scope()

    TC = TileConstants.get_tile_constants()
    d_tile_size = min(cfg.d_head, TC.p_max)
    n_d_tiles = math.ceil(cfg.d_head / TC.p_max)

    attn_out_shape = (cfg.bs, cfg.q_head, cfg.d_head, cfg.s_active)
    out = nl.ndarray(attn_out_shape, dtype=dtype, buffer=nl.shared_hbm)

    # Pre-load q and k_active from HBM into SBUF (required when qk_in_sb=True).
    q_free = cfg.bs * cfg.q_head * cfg.s_active
    q_input = sbm.alloc_stack((d_tile_size, n_d_tiles * q_free), dtype=q.dtype, buffer=nl.sbuf)
    for i_d in range(n_d_tiles):
        d_start = i_d * d_tile_size
        nisa.dma_copy(
            q_input[:, nl.ds(i_d * q_free, q_free)],
            q[nl.ds(d_start, d_tile_size), :],
        )

    k_free = cfg.bs * cfg.s_active
    k_active_input = sbm.alloc_stack((d_tile_size, n_d_tiles * k_free), dtype=k_active.dtype, buffer=nl.sbuf)
    for i_d in range(n_d_tiles):
        d_start = i_d * d_tile_size
        nisa.dma_copy(
            k_active_input[:, nl.ds(i_d * k_free, k_free)],
            k_active[nl.ds(d_start, d_tile_size), :],
        )

    # The stats export writes with tensor_copy, so the outputs must be in SBUF.
    s_active_bqh = cfg.bs * cfg.q_head * cfg.s_active
    n_bsq_full_tiles = s_active_bqh // TC.p_max
    bqh_rem = s_active_bqh % TC.p_max
    n_bsq_tiles = n_bsq_full_tiles + (1 if bqh_rem > 0 else 0)
    s_active_bqh_tile = TC.p_max if n_bsq_tiles > 1 else s_active_bqh

    fa_running_max = sbm.alloc_stack((s_active_bqh_tile, n_bsq_tiles), dtype=nl.float32, buffer=nl.sbuf)
    fa_running_sum = sbm.alloc_stack((s_active_bqh_tile, n_bsq_tiles), dtype=nl.float32, buffer=nl.sbuf)
    cp_softmax_stats_out = {
        "fa_running_max": fa_running_max,
        "fa_running_sum": fa_running_sum,
    }

    attention_tkg(
        q_input,
        k_active_input,
        v_active,
        k_prior,
        v_prior,
        mask,
        out,
        cfg,
        sbm,
        None,  # inv_freqs
        None,  # rope_pos_ids
        None,  # start_pos_ids
        None,  # sink
        None,  # active_blocks_table
        None,  # k_out
        cp_softmax_stats_out=cp_softmax_stats_out,
    )
    sbm.close_scope()
    return (out,)


def _cp_stats_torch_ref(
    q,
    k_active,
    v_active,
    k_prior,
    v_prior,
    mask,
    cfg,
    dtype,
):
    """Unnormalized attention output that return_cp_softmax_stats produces. Parameter names match the wrapper."""
    out = torch.zeros((cfg.bs, cfg.q_head, cfg.d_head, cfg.s_active), dtype=torch.float32)
    out, _ = attention_tkg_torch_ref[1](
        q=q,
        k_active=k_active,
        v_active=v_active,
        k_prior=k_prior,
        v_prior=v_prior,
        mask=mask,
        out=out,
        cfg=cfg,
        sbm=None,
        cp_softmax_stats_out={},
    )
    return {"golden_out": out}


def _hbm_out_descriptor(kernel_input):
    """The wrappers return the attention output in HBM as bf16 [B, H, d_head, s_active]."""
    cfg = kernel_input["cfg"]
    shape = (cfg.bs, cfg.q_head, cfg.d_head, cfg.s_active)
    return {"golden_out": np.zeros(shape, dtype="bfloat16")}


# qk_swap + DBG_TENSORS config: s_active_qh=32 satisfies the qk_swap column-tile constraints and
# s_active_bqh=128 fits one partition tile.
_DBG_QK_SWAP_BS = 4
_DBG_QK_SWAP_Q_HEAD = 8
_DBG_QK_SWAP_S_ACTIVE = 4
_DBG_QK_SWAP_S_PRIOR = 1024
_DBG_QK_SWAP_D_HEAD = 64
_DBG_QK_SWAP_BLOCK_LEN = 16


@nki.jit
def _attn_tkg_qkswap_dbg_wrapper(
    q,
    k_active,
    v_active,
    k_prior,
    v_prior,
    mask,
    active_blocks_table,
    cfg,
    dtype,
):
    """Call attention_tkg on a qk-swapped block-KV config with DBG_TENSORS; return only the attention output.

    q and k_active arrive in the qk_in_sb HBM layout and are loaded into SBUF first.
    """
    sbm = create_auto_alloc_manager(logger=Logger("SBM"))
    sbm.open_scope()

    TC = TileConstants.get_tile_constants()
    bs = _DBG_QK_SWAP_BS
    q_head = _DBG_QK_SWAP_Q_HEAD
    s_active = _DBG_QK_SWAP_S_ACTIVE
    d_head = _DBG_QK_SWAP_D_HEAD
    s_prior = _DBG_QK_SWAP_S_PRIOR
    block_len = _DBG_QK_SWAP_BLOCK_LEN

    d_tile = min(d_head, TC.p_max)
    n_d_tiles = math.ceil(d_head / TC.p_max)

    # Pre-load Q from HBM into SBUF (qk_in_sb contract).
    q_free = bs * q_head * s_active
    q_input = sbm.alloc_stack((d_tile, n_d_tiles * q_free), dtype=q.dtype, buffer=nl.sbuf)
    for i_d in range(n_d_tiles):
        d_start = i_d * d_tile
        nisa.dma_copy(q_input[:, nl.ds(i_d * q_free, q_free)], q[nl.ds(d_start, d_tile), :])

    # Pre-load K_active from HBM into SBUF.
    k_free = bs * s_active
    k_active_input = sbm.alloc_stack((d_tile, n_d_tiles * k_free), dtype=k_active.dtype, buffer=nl.sbuf)
    for i_d in range(n_d_tiles):
        d_start = i_d * d_tile
        nisa.dma_copy(
            k_active_input[:, nl.ds(i_d * k_free, k_free)],
            k_active[nl.ds(d_start, d_tile), :],
        )

    # Allocate main attention output.
    out = nl.ndarray((bs, q_head, d_head, s_active), dtype=dtype, buffer=nl.shared_hbm)

    s_active_bqh = bs * q_head * s_active  # = 128 (fits in one p_max tile)
    qk_shape = (TC.p_max, s_prior // TC.p_max, s_active_bqh)
    reduced_shape = (1, 1, s_active_bqh)

    DBG_QK = nl.ndarray(qk_shape, dtype=nl.float32, buffer=nl.shared_hbm)
    DBG_QK_MAX = nl.ndarray(reduced_shape, dtype=nl.float32, buffer=nl.shared_hbm)
    DBG_QK_EXP = nl.ndarray(qk_shape, dtype=dtype, buffer=nl.shared_hbm)
    DBG_EXP_SUM = nl.ndarray(reduced_shape, dtype=nl.float32, buffer=nl.shared_hbm)

    _, resize_factor = resize_cache_block_len_for_attention_tkg_kernel(
        s_prior // block_len,
        block_len,
        1,  # lnc=1
        TC.p_max,
        bs,
        q_head,
        s_active,
        full_sprior=s_prior,
        enable_fa_s_prior_tiling=True,
    )
    n_logical_folds = active_blocks_table.shape[1] * resize_factor // TC.p_max
    DBG_ACTIVE_TABLE = nl.ndarray(
        (TC.p_max, n_logical_folds, bs),
        dtype=nl.int32,
        buffer=nl.shared_hbm,
    )

    DBG_TENSORS = (DBG_QK, DBG_QK_MAX, DBG_QK_EXP, DBG_EXP_SUM, DBG_ACTIVE_TABLE)

    attention_tkg(
        q_input,
        k_active_input,
        v_active,
        k_prior,
        v_prior,
        mask,
        out,
        cfg,
        sbm,
        None,  # inv_freqs
        None,  # rope_pos_ids
        None,  # start_pos_ids
        None,  # sink
        active_blocks_table,
        None,  # k_out
        DBG_TENSORS=DBG_TENSORS,
    )
    sbm.close_scope()
    return (out,)


def _dbg_qk_swap_torch_ref(q, k_active, v_active, k_prior, v_prior, mask, active_blocks_table, cfg, dtype):
    """Attention output of the qk-swapped DBG wrapper. Parameter names match the wrapper."""
    out = torch.zeros((cfg.bs, cfg.q_head, cfg.d_head, cfg.s_active), dtype=torch.float32)
    out, _ = attention_tkg_torch_ref[1](
        q=q,
        k_active=k_active,
        v_active=v_active,
        k_prior=k_prior,
        v_prior=v_prior,
        # The reference takes the [s_ctx, B, N, s_active] layout; the kernel gets the qk_swap one.
        mask=mask.permute(3, 0, 1, 2),
        out=out,
        cfg=cfg,
        sbm=None,
        active_blocks_table=active_blocks_table,
    )
    return {"golden_out": out}


def _compact_physical_cache(inputs: dict) -> dict:
    """Shrink k_prior/v_prior to the blocks the active table references and renumber the table."""
    table = inputs["active_blocks_table"]
    used = np.unique(table[table >= 0])
    remap = np.full(inputs["k_prior"].shape[0], -1, dtype=np.int32)
    remap[used] = np.arange(used.size, dtype=np.int32)
    inputs["active_blocks_table"] = np.where(table >= 0, remap[np.maximum(table, 0)], table).astype(np.int32)
    inputs["k_prior"] = inputs["k_prior"][used]
    inputs["v_prior"] = inputs["v_prior"][used]
    return inputs


@pytest_test_metadata(name="Attention TKG Coverage")
@pytest_marks(["attention", "tkg"])
@final
class TestAttentionTkgCoverage:
    """Config-gated attention_tkg paths that the main suite does not reach."""

    @pytest.mark.fast
    def test_return_cp_softmax_stats(self, test_manager: Orchestrator, platform_target: Platforms):
        """CP softmax-stats export through a wrapper that supplies cp_softmax_stats_out.

        With return_cp_softmax_stats the output is unnormalized; the reference matches that.
        """
        np.random.seed(42)

        cfg = AttnTKGConfig(
            bs=_CP_BS,
            q_head=_CP_Q_HEAD,
            s_active=_CP_S_ACTIVE,
            curr_sprior=_CP_S_PRIOR,
            full_sprior=_CP_S_PRIOR,
            d_head=_CP_D_HEAD,
            block_len=0,
            tp_k_prior=True,
            strided_mm1=False,
            qk_in_sb=True,
            return_cp_softmax_stats=True,
        )
        dtype = nl.bfloat16
        lnc = 1

        # q / k_active in the qk_in_sb layout: (d_head, tokens).
        q_shape = (_CP_D_HEAD, _CP_BS * _CP_Q_HEAD * _CP_S_ACTIVE)
        k_active_shape = (_CP_D_HEAD, _CP_BS * _CP_S_ACTIVE)
        k_prior_shape = (_CP_BS, 1, _CP_S_PRIOR, _CP_D_HEAD)
        v_prior_shape = (_CP_BS, 1, _CP_S_PRIOR, _CP_D_HEAD)
        v_active_shape = (_CP_BS, 1, _CP_S_ACTIVE, _CP_D_HEAD)

        # Non-qk-swapped mask layout: (s_ctx, B, N, s_active).
        cache_lens = np.array([_CP_S_PRIOR - _CP_S_ACTIVE], dtype=np.float32)
        mask_tensor = build_full_attention_mask(
            cache_lens=torch.from_numpy(cache_lens),
            batch=_CP_BS,
            num_heads=_CP_Q_HEAD,
            s_active=_CP_S_ACTIVE,
            s_ctx=_CP_S_PRIOR,
            lnc=lnc,
            block_len=0,
            include_active_mask=True,
            transposed=True,
            enable_fa_s_prior_tiling=True,
            fuse_rope=False,
        )
        mask = np.ascontiguousarray(mask_tensor.numpy().astype(np.uint8))

        gen = np_random_sample()
        q = gen(shape=q_shape, dtype=dtype, name="q")
        k_active = gen(shape=k_active_shape, dtype=dtype, name="k_active")
        k_prior = gen(shape=k_prior_shape, dtype=dtype, name="k_prior")
        v_prior = gen(shape=v_prior_shape, dtype=dtype, name="v_prior")
        v_active = gen(shape=v_active_shape, dtype=dtype, name="v_active")

        kernel_input = {
            "q": q,
            "k_active": k_active,
            "v_active": v_active,
            "k_prior": k_prior,
            "v_prior": v_prior,
            "mask": mask,
            "cfg": cfg,
            "dtype": dtype,
        }

        compiler_args = CompilerArgs(logical_nc_config=lnc, platform_target=platform_target)

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_attn_tkg_cp_stats_wrapper,
            torch_ref=torch_ref_wrapper(_cp_stats_torch_ref),
            kernel_input_generator=lambda _tc: kernel_input,
            output_tensor_descriptor=_hbm_out_descriptor,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=1e-2,
            atol=1e-5,
        )

    @pytest.mark.fast
    def test_offline_softmax_multitile_accumulation(self, test_manager: Orchestrator, platform_target: Platforms):
        """Offline softmax with PV array tiling (pv_dense_factor=2): column tiles are summed after normalization.

        curr_sprior=8192 is the largest length without FA tiling (the threshold is strict), so the softmax
        stays offline, and it is below the 10240 minimum of the swapped-PV layout.
        """
        np.random.seed(42)
        cfg = AttnTKGConfig(
            bs=4,
            q_head=32,
            s_active=1,
            curr_sprior=8192,
            full_sprior=8192,
            d_head=64,
            block_len=16,
            tp_k_prior=True,
            strided_mm1=False,
            qk_in_sb=True,
            # out_in_sb defaults to False; HBM output is fine here
        )
        compiler_args = CompilerArgs(logical_nc_config=1, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            **asdict(AttnTKGTestParams(use_auto_alloc=True)),
        )

    @pytest.mark.fast
    def test_pv_swapped_vdma_batch_nonswapped_qk(self, test_manager: Orchestrator, platform_target: Platforms):
        """Swapped-PV layout with qk_swapped=False and V DMAs batched across folds and batches.

        s_active_qh=16 needs bs % 8 == 0 to QK-swap, so bs=4 stays unswapped. s_active == block_len
        leaves no partial active block to stitch into V.
        """
        np.random.seed(42)
        cfg = AttnTKGConfig(
            bs=4,
            q_head=1,
            s_active=16,
            curr_sprior=10240,
            full_sprior=10240,
            d_head=64,
            block_len=16,
            tp_k_prior=True,
            strided_mm1=False,
            qk_in_sb=True,
            out_in_sb=True,  # required by _use_pv_swapped_layout
        )
        compiler_args = CompilerArgs(logical_nc_config=1, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            **asdict(AttnTKGTestParams(use_auto_alloc=True)),
        )

    @pytest.mark.fast
    def test_dbg_tensors_batch_tiling(self, test_manager: Orchestrator, platform_target: Platforms):
        """DBG_TENSORS with FA tiling and batch tiling (bs=5 exceeds the 4-batch SBUF budget).

        The debug max / exp-sum stores take the zero-filled full-batch path. The reference skips every
        DBG tensor for this config, so only golden_out is compared.
        """
        np.random.seed(42)
        # qk_in_sb=True is required because fuse_rope=False.
        cfg = AttnTKGConfig(
            bs=5,
            q_head=8,
            s_active=7,
            curr_sprior=8320,
            full_sprior=8320,
            d_head=64,
            block_len=0,
            tp_k_prior=True,
            qk_in_sb=True,
        )
        compiler_args = CompilerArgs(logical_nc_config=1, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            **asdict(AttnTKGTestParams(DBG=True)),
        )

    @pytest.mark.fast
    def test_lnc2_sprior_sharded_qk_swapped_gpsimd(self, test_manager: Orchestrator, platform_target: Platforms):
        """LNC2 s_prior sharding (bs=1 cannot batch-shard) with qk_swap and the default use_gpsimd_sb2sb.

        Exercises the GPSIMD partition padding and cross-core exchange in the swapped max / exp-sum reductions.
        """
        np.random.seed(42)
        cfg = AttnTKGConfig(
            bs=1,
            q_head=32,
            s_active=4,
            curr_sprior=1024,
            full_sprior=1024,
            d_head=64,
            block_len=16,
            tp_k_prior=True,
            strided_mm1=False,
            qk_in_sb=True,
            k_out_in_sb=True,
        )
        compiler_args = CompilerArgs(logical_nc_config=2, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            **asdict(AttnTKGTestParams(use_auto_alloc=True)),
        )

    @pytest.mark.fast
    def test_block_kv_dbg_active_table(self, test_manager: Orchestrator, platform_target: Platforms):
        """Block KV + qk_swap with DBG_TENSORS: stores the debug active-block table and the swapped debug QK.

        Only the attention output is compared; the debug tensors are not returned.
        """
        np.random.seed(42)
        cfg = AttnTKGConfig(
            bs=_DBG_QK_SWAP_BS,
            q_head=_DBG_QK_SWAP_Q_HEAD,
            s_active=_DBG_QK_SWAP_S_ACTIVE,
            curr_sprior=_DBG_QK_SWAP_S_PRIOR,
            full_sprior=_DBG_QK_SWAP_S_PRIOR,
            d_head=_DBG_QK_SWAP_D_HEAD,
            block_len=_DBG_QK_SWAP_BLOCK_LEN,
            tp_k_prior=True,
            strided_mm1=False,
            qk_in_sb=True,
            k_out_in_sb=True,
        )
        dtype = nl.bfloat16

        bs = cfg.bs
        q_head = cfg.q_head
        s_active = cfg.s_active
        d_head = cfg.d_head
        s_prior = cfg.curr_sprior
        block_len = cfg.block_len

        num_blocks = bs * s_prior // block_len
        q_shape = (d_head, bs * q_head * s_active)
        k_active_shape = (d_head, bs * s_active)
        k_prior_shape = (num_blocks, block_len, d_head)
        v_prior_shape = (num_blocks, block_len, d_head)
        v_active_shape = (bs, 1, s_active, d_head)

        lnc = 1
        pos_id = generate_cache_lens(bs, s_prior, s_active, mode="normal")
        cache_lens_torch = torch.from_numpy(np.asarray(pos_id).flatten()).to(torch.float32)
        mask_np = (
            build_full_attention_mask(
                cache_lens=cache_lens_torch,
                batch=bs,
                num_heads=q_head,
                s_active=s_active,
                s_ctx=s_prior,
                lnc=lnc,
                block_len=block_len,
                include_active_mask=True,
                transposed=True,
                enable_fa_s_prior_tiling=True,
                fuse_rope=False,
            )
            .numpy()
            .astype(np.uint8)
        )
        # qk_swap uses the [B, N, s_active, s_ctx] mask layout.
        mask_np = np.ascontiguousarray(mask_np.transpose(1, 2, 3, 0))

        active_blocks_table = gen_deterministic_active_block_table(
            bs, s_prior, s_active, pos_id, block_len, num_blocks
        ).astype(np.int32)

        gen = np_random_sample()
        q = gen(shape=q_shape, dtype=dtype, name="q")
        k_active = gen(shape=k_active_shape, dtype=dtype, name="k_active")
        k_prior = gen(shape=k_prior_shape, dtype=dtype, name="k_prior")
        v_prior = gen(shape=v_prior_shape, dtype=dtype, name="v_prior")
        v_active = gen(shape=v_active_shape, dtype=dtype, name="v_active")

        kernel_input = {
            "q": q,
            "k_active": k_active,
            "v_active": v_active,
            "k_prior": k_prior,
            "v_prior": v_prior,
            "mask": mask_np,
            "active_blocks_table": active_blocks_table,
            "cfg": cfg,
            "dtype": dtype,
        }

        compiler_args = CompilerArgs(logical_nc_config=lnc, platform_target=platform_target)

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_attn_tkg_qkswap_dbg_wrapper,
            torch_ref=torch_ref_wrapper(_dbg_qk_swap_torch_ref),
            kernel_input_generator=lambda _tc: kernel_input,
            output_tensor_descriptor=_hbm_out_descriptor,
        )
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            rtol=1e-2,
            atol=1e-5,
        )

    @pytest.mark.fast
    def test_dbg_bsq_remainder_with_sink(self, test_manager: Orchestrator, platform_target: Platforms):
        """DBG max / exp-sum stores over one full and one partial BSQ tile (s_active_bqh=160).

        The sink adds a final reduction stage, which leaves the stored max negated.
        """
        np.random.seed(42)
        cfg = AttnTKGConfig(
            bs=4,
            q_head=8,
            s_active=5,
            curr_sprior=1024,
            full_sprior=1024,
            d_head=64,
            block_len=16,
            tp_k_prior=True,
            strided_mm1=False,
            qk_in_sb=True,
        )
        compiler_args = CompilerArgs(logical_nc_config=1, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            **asdict(AttnTKGTestParams(test_sink=True, DBG=True)),
        )

    @pytest.mark.fast
    def test_qk_swap_partial_last_mm1_group(self, test_manager: Orchestrator, platform_target: Platforms):
        """qk_swapped with curr_sprior=1280: the last mm1 group is partial, so each k_tile holds one group.

        The block resize reduces block_len to gcd(16, 1280 // 128) = 2, which disables the DMA
        transpose and so qk_row_tile_factor=1: mm1 groups are 512 wide and 1280 % 512 != 0.
        """
        np.random.seed(42)
        cfg = AttnTKGConfig(
            bs=16,
            q_head=8,
            s_active=1,
            curr_sprior=1280,
            full_sprior=1280,
            d_head=64,
            block_len=16,
            tp_k_prior=True,
            strided_mm1=False,
            qk_in_sb=True,
        )
        compiler_args = CompilerArgs(logical_nc_config=1, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            **asdict(AttnTKGTestParams(use_auto_alloc=True)),
        )

    @pytest.mark.fast
    def test_block_kv_physical_cache_below_p_max_blocks(self, test_manager: Orchestrator, platform_target: Platforms):
        """Block KV whose physical cache holds 63 blocks: inactive table slots keep block 0.

        The block table has 128 slots, of which the sequence uses 63; the rest are inactive. The cache
        is compacted to the 63 used blocks, so no whole p_max range of physical blocks exists to spread
        the inactive gathers across and they keep the cast-to-zero index.
        """
        np.random.seed(42)
        cfg = AttnTKGConfig(
            bs=1,
            q_head=8,
            s_active=1,
            curr_sprior=2048,
            full_sprior=2048,
            d_head=64,
            block_len=16,
            tp_k_prior=True,
            strided_mm1=False,
            qk_in_sb=True,
        )
        compiler_args = CompilerArgs(logical_nc_config=1, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            sequence_lengths=[1000],
            input_transform=_compact_physical_cache,
            **asdict(AttnTKGTestParams()),
        )

    @pytest.mark.fast
    def test_swapped_pv_unbatched_vdma_eleven_folds(self, test_manager: Orchestrator, platform_target: Platforms):
        """Swapped-PV path with 11 K/V folds per batch: V DMAs are issued one fold at a time.

        With FA tiling disabled all 11 folds (curr_sprior=22528) sit in one tile. 11 is prime and 11*16 exceeds the V
        DMA cap (160), so no fold count above 1 divides it and the batch search falls through to a
        single fold per DMA with no batch batching.
        """
        np.random.seed(42)
        cfg = AttnTKGConfig(
            bs=4,
            q_head=8,
            s_active=4,
            curr_sprior=22528,
            full_sprior=22528,
            d_head=64,
            block_len=16,
            tp_k_prior=True,
            strided_mm1=False,
            qk_in_sb=True,
            out_in_sb=True,
            enable_fa_s_prior_tiling=False,
        )
        compiler_args = CompilerArgs(logical_nc_config=1, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            **asdict(AttnTKGTestParams(use_auto_alloc=True)),
        )

    @pytest.mark.fast
    def test_no_fa_sprior_tiles_exceed_psum_bank(self, test_manager: Orchestrator, platform_target: Platforms):
        """FA tiling disabled at curr_sprior=65536: 512 s_prior tiles in the single tile.

        The softmax sum reduction keeps one PSUM column per s_prior tile within one bank (psum_f_max=512),
        so the appended active-KV tile would be the 513th column; the kernel overwrites the window tail.
        """
        np.random.seed(42)
        cfg = AttnTKGConfig(
            bs=1,
            q_head=1,
            s_active=1,
            curr_sprior=65536,
            full_sprior=65536,
            d_head=64,
            block_len=0,
            tp_k_prior=True,
            strided_mm1=False,
            use_pos_id=True,
            qk_in_sb=True,
            enable_fa_s_prior_tiling=False,
        )
        compiler_args = CompilerArgs(logical_nc_config=1, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            **asdict(AttnTKGTestParams()),
        )
