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
import contextlib
import math
import os
from dataclasses import asdict, replace
from functools import lru_cache
from unittest import mock

import nki

from test.integration.nkilib.core.attention.test_attention_tkg_seq_packed import (
    FP8_PACKED_AUTO_ALLOC_UNPACKED_CASES,
    GPT_OSS_20B_TP8_UTIL50_LENGTHS,
    GPT_OSS_120B_TP8_UTIL50_LENGTHS,
    UNPACKED_SWEEP_CASES,
)
from test.integration.nkilib.core.attention.test_attention_tkg_utils import (
    AttnTKGTestParams,
    build_active_attention_mask,
    build_swa_positions,
    cfg_repr,
    gen_deterministic_active_block_table,
    generate_cache_lens,
    generate_pow_range,
    get_bqs_tile_parameters,
    get_debug_tensor_shapes,
    print_test_config,
)
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

try:
    from test.integration.nkilib.core.attention.test_attention_tkg_model_config import (
        attention_tkg_model_configs,
    )
except ImportError:
    attention_tkg_model_configs = []

from typing import Any, Callable, Optional, final

import neuron_dtypes as dt
import nki.isa as nisa
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
from nkilib.core.attention import attention_tkg as tkg
from nkilib.core.attention.attention_tkg import (
    AttnTKGConfig,
    TileConstants,
    _compute_tile_params,
    attention_tkg,
    is_batch_sharded,
    is_s_prior_sharded,
    resize_cache_block_len_for_attention_tkg_kernel,
    uses_flash_attention,
)
from nkilib.core.attention.attention_tkg_torch import attention_tkg_torch_ref
from nkilib.core.attention.attention_tkg_utils import (
    is_qk_swapped,
    uses_batch_tiling,
)
from nkilib.core.attention.gen_mask_tkg_torch import build_full_attention_mask
from nkilib.core.utils.allocator import SbufManager, create_auto_alloc_manager, sizeinbytes
from nkilib.core.utils.logging import Logger
from typing_extensions import override

from test.integration.nkilib.utils.tensor_generators import np_random_sample, np_random_sample_fp8
from test.utils.common_dataclasses import (
    MODEL_TEST_TYPE,
    TKG_INFERENCE_ARGS,
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    Platforms,
)
from test.utils.comparators import maxAllClose
from test.utils.coverage_parametrized_tests import BoundedRange, FilterResult
from test.utils.metadata_loader import load_model_configs
from test.utils.metrics_collector import IMetricsCollector
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.tensor_histogram import TensorHistogram
from test.utils.test_orchestrator import Orchestrator

P_MAX = 128
FP8_TEST_DTYPE = nl.float8_e4m3
# These parameters are chosen such that tests generated all take <1 min
MAX_B = 32
MAX_Q_HEAD = 16
MAX_S_ACTIVE = 8
MAX_S_PRIOR = 2**14


@nki.jit
def attn_tkg_wrapper(
    q,
    k_active,
    v_active,
    k_prior,
    v_prior,
    mask,
    inv_freqs,
    rope_pos_ids,
    start_pos_ids,
    sink,
    active_blocks_table,
    append_active_mask,
    attn_out_shape,
    attn_out_sb_shape,
    k_out_shape,
    cfg: AttnTKGConfig,
    dtype,
    lnc,
    use_auto_alloc,
    DBG,
    max_context_len=None,
):
    # Dummy validation step so that invalid configurations are verified early in test
    _compute_tile_params(
        cfg, TileConstants.get_tile_constants(), q, k_prior, v_prior, k_active, v_active, active_blocks_table
    )

    is_block_kv = cfg.block_len > 0
    if not use_auto_alloc:
        # Leave some room for compiler allocated usage
        sbm = SbufManager(
            0,
            nl.tile_size.total_available_sbuf_size - 16 * 1024,
            Logger(
                "SBM",
            ),
        )  # LogLevel.DEBUG))
    else:
        sbm = create_auto_alloc_manager(logger=Logger("SBM"))
    sbm.open_scope()

    # Create output tensors
    d_tile_size = min(cfg.d_head, P_MAX)
    n_d_tiles = math.ceil(cfg.d_head / P_MAX)
    out_buffer = nl.sbuf if cfg.out_in_sb else nl.shared_hbm
    k_out_buffer = nl.sbuf if cfg.k_out_in_sb else nl.shared_hbm
    if cfg.out_in_sb:
        out = sbm.alloc_stack(attn_out_sb_shape, dtype=dtype, buffer=nl.sbuf)
    else:
        out = nl.ndarray(attn_out_shape, dtype=dtype, buffer=out_buffer)
    k_out = None
    if cfg.fuse_rope:
        # assert False
        if cfg.k_out_in_sb:
            k_out = sbm.alloc_stack(k_out_shape, dtype=dtype, buffer=k_out_buffer)
        else:
            k_out = nl.ndarray(k_out_shape, dtype=dtype, buffer=k_out_buffer)

    # Load QK if kernel wants SB inputs
    if cfg.qk_in_sb:
        q_free = cfg.bs * cfg.q_head * cfg.s_active
        q_input = sbm.alloc_stack((d_tile_size, n_d_tiles * q_free), dtype=q.dtype, buffer=nl.sbuf)
        for i_d in range(n_d_tiles):
            d_start = i_d * d_tile_size
            nisa.dma_copy(
                q_input[:, i_d * q_free : (i_d + 1) * q_free],
                q[d_start : d_start + d_tile_size, :],
            )
        k_free = cfg.bs * cfg.s_active
        k_active_input = sbm.alloc_stack((d_tile_size, n_d_tiles * k_free), dtype=k_active.dtype, buffer=nl.sbuf)
        for i_d in range(n_d_tiles):
            d_start = i_d * d_tile_size
            nisa.dma_copy(
                k_active_input[:, i_d * k_free : (i_d + 1) * k_free],
                k_active[d_start : d_start + d_tile_size, :],
            )
    else:
        q_input = q
        k_active_input = k_active

    DBG_TENSORS = None
    if DBG:
        TC = TileConstants.get_tile_constants()

        qk_shape, reduced_shape = get_debug_tensor_shapes(TC.p_max, cfg, lnc)
        DBG_QK = nl.ndarray(qk_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        DBG_QK_MAX = nl.ndarray(reduced_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        DBG_QK_EXP = nl.ndarray(qk_shape, dtype=dtype, buffer=nl.shared_hbm)
        DBG_EXP_SUM = nl.ndarray(reduced_shape, dtype=nl.float32, buffer=nl.shared_hbm)
        DBG_TENSORS = (DBG_QK, DBG_QK_MAX, DBG_QK_EXP, DBG_EXP_SUM)

        if is_block_kv:
            _, resize_factor = resize_cache_block_len_for_attention_tkg_kernel(
                cfg.curr_sprior // cfg.block_len,
                cfg.block_len,
                lnc,
                TC.p_max,
                cfg.bs,
                cfg.q_head,
                cfg.s_active,
                full_sprior=cfg.full_sprior,
                enable_fa_s_prior_tiling=cfg.enable_fa_s_prior_tiling,
                fuse_rope=cfg.fuse_rope,
            )
            DBG_ACTIVE_TABLE = nl.ndarray(
                (TC.p_max, active_blocks_table.shape[1] * resize_factor // TC.p_max, cfg.bs),
                dtype=nl.int32,
                buffer=nl.shared_hbm,
            )
            DBG_TENSORS = DBG_TENSORS + (DBG_ACTIVE_TABLE,)

    attn_out, k_out = attention_tkg(
        q_input,
        k_active_input,
        v_active,
        k_prior,
        v_prior,
        mask,
        out,
        cfg,
        sbm,
        inv_freqs,
        rope_pos_ids,
        start_pos_ids,
        sink,
        active_blocks_table,
        k_out,
        DBG_TENSORS=DBG_TENSORS,
        max_context_len=max_context_len,
        active_mask=append_active_mask,
    )

    # Handle output if needed
    if cfg.out_in_sb:
        out_bqh = cfg.bs * cfg.q_head * cfg.s_active
        attn_out_hbm = nl.ndarray(attn_out_shape, dtype=attn_out.dtype, buffer=nl.shared_hbm, name="attn_out_hbm")
        for i_d in range(n_d_tiles):
            d_start = i_d * d_tile_size
            src_offset = i_d * out_bqh
            nisa.dma_copy(
                dst=attn_out_hbm[d_start : d_start + d_tile_size, :],
                src=attn_out[:, src_offset : src_offset + out_bqh],
            )
        attn_out = attn_out_hbm

    if cfg.k_out_in_sb and cfg.fuse_rope:
        k_out_hbm = nl.ndarray(k_out.shape, dtype=k_out.dtype, buffer=nl.shared_hbm, name='k_out_hbm')
        nisa.dma_copy(dst=k_out_hbm, src=k_out)
        k_out = k_out_hbm

    sbm.close_scope()

    out = (attn_out,)
    if cfg.fuse_rope:
        out = out + (k_out,)
    if DBG:
        out = out + (DBG_QK, DBG_QK_MAX, DBG_QK_EXP, DBG_EXP_SUM)
        if is_block_kv:
            out = out + (DBG_ACTIVE_TABLE,)

    return out


def run_attention_tkg_test(
    test_manager: Orchestrator,
    compiler_args: CompilerArgs,
    cfg: AttnTKGConfig,
    dtype: str,
    test_sink: bool,
    fp8_kv: bool,
    sliding_window: int,
    is_negative_test_case: bool = False,
    DBG: bool = False,
    use_auto_alloc: bool = False,
    max_context_len_value: Optional[int] = None,
    sequence_lengths: Optional[list[int]] = None,
    input_transform: Optional[Callable[[dict], dict]] = None,
    append_active_kv: bool = False,
):
    """Run one attention_tkg config against the torch reference.

    input_transform, when given, rewrites the generated inputs before both the kernel and the
    reference see them. Use it to make a test SENSITIVE: with i.i.d. inputs the softmax is flat, so
    one key out of s_prior moves the output by roughly 1/s_prior, which at s_prior 1024 sits under the
    bf16 tolerance and would pass even if the kernel dropped that key entirely.

    append_active_kv builds append inputs (a window that may be full; with a pre-generated mask, a
    prior-only mask plus active_mask) and asserts the kernel took the append. The reference needs no
    flag: it appends whenever use_pos_id is set or active_mask is given, except under DBG_TENSORS.
    """
    np.random.seed(42)

    lnc = compiler_args.logical_nc_config
    is_block_kv = cfg.block_len != 0

    if fp8_kv:
        relative_tolerance, absolute_tolerance = 3e-2, 3e-2
    else:
        relative_tolerance, absolute_tolerance = 1e-2, 1e-5

    # KV cache dtype for this config (used to derive the is_2byte_kv arg of is_qk_swapped).
    kv_dtype = FP8_TEST_DTYPE if fp8_kv else dtype

    # Shapes that differ base on config
    q_shape = (
        (cfg.d_head, cfg.bs * cfg.q_head * cfg.s_active)
        if cfg.qk_in_sb
        else (cfg.bs, cfg.q_head, cfg.s_active, cfg.d_head)
    )
    k_active_shape = (cfg.d_head, cfg.bs * cfg.s_active) if cfg.qk_in_sb else (cfg.bs, 1, cfg.s_active, cfg.d_head)
    if is_block_kv:
        assumed_num_cache_blocks = cfg.bs * cfg.curr_sprior // cfg.block_len
        if cfg.fp8_packed:
            k_prior_shape = (assumed_num_cache_blocks, cfg.block_len // 2, cfg.d_head, 2)
        else:
            k_prior_shape = (assumed_num_cache_blocks, cfg.block_len, cfg.d_head)
        v_prior_shape = (assumed_num_cache_blocks, cfg.block_len, cfg.d_head)
    else:
        k_prior_shape = (
            (cfg.bs, 1, cfg.full_sprior, cfg.d_head) if cfg.tp_k_prior else (cfg.bs, 1, cfg.d_head, cfg.full_sprior)
        )
        v_prior_shape = (cfg.bs, 1, cfg.full_sprior, cfg.d_head)

    n_d_tiles = math.ceil(cfg.d_head / P_MAX)
    d_tile_size = min(cfg.d_head, P_MAX)
    if cfg.out_in_sb:
        attn_out_shape = (cfg.d_head, cfg.bs * cfg.q_head * cfg.s_active)
        attn_out_sb_shape = (d_tile_size, n_d_tiles * cfg.bs * cfg.q_head * cfg.s_active)
    else:
        attn_out_shape = (cfg.bs, cfg.q_head, cfg.d_head, cfg.s_active)
        attn_out_sb_shape = None
    k_out_shape = (cfg.d_head, cfg.bs * cfg.s_active) if cfg.k_out_in_sb else (cfg.bs, 1, cfg.d_head, cfg.s_active)

    # Generate pos_id outside of tensor_gen so it stays the same for all inputs.
    if sequence_lengths is not None:
        lengths = np.asarray(sequence_lengths, dtype=np.int32)
        assert lengths.shape == (cfg.bs,)
        assert np.all(lengths >= cfg.s_active)
        # Without append the caller owes the kernel s_active spare slots, so the prior content can only
        # reach curr_sprior - s_active. Appending removes that debt, so a sequence may fill the window.
        max_len = cfg.curr_sprior + (cfg.s_active if append_active_kv else 0)
        assert np.all(lengths <= max_len)
        pos_id = lengths[:, None] - cfg.s_active
    else:
        pos_id = generate_cache_lens(cfg.bs, cfg.curr_sprior, cfg.s_active, mode="normal")
    if max_context_len_value is not None:
        assert sequence_lengths is None
        max_pos = cfg.curr_sprior - cfg.s_active
        pos_id = generate_cache_lens(
            cfg.bs, cfg.curr_sprior, cfg.s_active, mean_frac=max_context_len_value / (2 * max_pos)
        )
        pos_id = np.clip(pos_id, 0, max_context_len_value - cfg.s_active)
        pos_id[0] = max_context_len_value - cfg.s_active  # ensure at least one batch hits the max

    def input_generator(test_config):
        random_gen = np_random_sample()

        if fp8_kv:
            kv_random_gen = np_random_sample_fp8()
            kv_dtype = FP8_TEST_DTYPE
        else:
            kv_random_gen = random_gen
            kv_dtype = dtype

        q = random_gen(shape=q_shape, dtype=dtype, name='q')
        k_active = kv_random_gen(shape=k_active_shape, dtype=kv_dtype, name='k_active').astype(kv_dtype)
        v_active = kv_random_gen(shape=(cfg.bs, 1, cfg.s_active, cfg.d_head), dtype=kv_dtype, name='v_active').astype(
            kv_dtype
        )
        k_prior = kv_random_gen(shape=k_prior_shape, dtype=kv_dtype, name='k_prior').astype(kv_dtype)
        v_prior = kv_random_gen(shape=v_prior_shape, dtype=kv_dtype, name='v_prior').astype(kv_dtype)

        if cfg.use_pos_id:
            active_mask = (
                build_active_attention_mask(batch=cfg.bs, num_heads=cfg.q_head, s_active=cfg.s_active, transposed=True)
                .numpy()
                .astype(np.bool_)
            )
        else:
            # TODO: migrate to gen_mask_tkg_hbm_torch_ref so this test shares the
            # same swap-aware mask reference as attention_block_tkg.
            # This requires flat-KV support for non-strided MM1 in the HBM reference.
            cache_lens_torch = torch.from_numpy(np.asarray(pos_id).flatten()).to(torch.float32)
            active_mask = (
                build_full_attention_mask(
                    cache_lens=cache_lens_torch,
                    batch=cfg.bs,
                    num_heads=cfg.q_head,
                    s_active=cfg.s_active,
                    s_ctx=cfg.curr_sprior,
                    lnc=lnc,
                    block_len=cfg.block_len,
                    include_active_mask=not append_active_kv,
                    transposed=True,
                    enable_fa_s_prior_tiling=cfg.enable_fa_s_prior_tiling,
                    fuse_rope=cfg.fuse_rope,
                )
                .numpy()
                .astype(np.bool_)
            )
            if is_qk_swapped(
                bs=cfg.bs,
                q_head=cfg.q_head,
                d_head=cfg.d_head,
                s_active=cfg.s_active,
                curr_sprior=cfg.curr_sprior,
                lnc=lnc,
                p_max=P_MAX,
                is_block_kv=is_block_kv,
                is_2byte_kv=sizeinbytes(kv_dtype) == 2,
                fp8_packed=cfg.fp8_packed,
                fuse_rope=cfg.fuse_rope,
            ):
                active_mask = np.ascontiguousarray(active_mask.transpose(1, 2, 3, 0))  # [s_ctx,B,N,S]->[B,N,S,s_ctx]
        active_mask = np.ascontiguousarray(active_mask, dtype=np.uint8)

        # With a pre-generated mask, appending needs the active mask as a separate input: `mask` above
        # is prior-only. With use_pos_id, `mask` already IS the active mask.
        append_active_mask = None
        if append_active_kv and not cfg.use_pos_id:
            append_active_mask = (
                build_active_attention_mask(batch=cfg.bs, num_heads=cfg.q_head, s_active=cfg.s_active, transposed=True)
                .numpy()
                .astype(np.uint8)
            )

        inv_freqs = np.random.random(size=(cfg.d_head // 2, 1)).astype(np.float32) if cfg.fuse_rope else None
        start_pos_ids, rope_pos_ids = None, None
        if cfg.fuse_rope or cfg.use_pos_id:
            if sliding_window > 0:
                start_pos_ids, rope_pos_ids = build_swa_positions(
                    pos_id=pos_id,
                    bs=cfg.bs,
                    s_active=cfg.s_active,
                    sliding_window=sliding_window,
                    cache_len=cfg.curr_sprior,
                    block_len=cfg.block_len,
                )
            else:
                rope_pos_ids = (
                    np.broadcast_to(pos_id, (cfg.bs, cfg.s_active)).astype(np.float32)
                    + np.arange(cfg.s_active, dtype=np.float32)[np.newaxis, :]
                )
        active_blocks_table = (
            gen_deterministic_active_block_table(
                cfg.bs, cfg.curr_sprior, cfg.s_active, pos_id, cfg.block_len, cfg.bs * cfg.curr_sprior // cfg.block_len
            ).astype(np.int32)
            if is_block_kv
            else None
        )
        sink = random_gen(shape=(cfg.q_head, 1), dtype=np.float32, name='sink') if test_sink else None

        return {
            "q": q,
            "k_active": k_active,
            "v_active": v_active,
            "k_prior": k_prior,
            "v_prior": v_prior,
            "mask": active_mask,
            "inv_freqs": inv_freqs,
            "rope_pos_ids": rope_pos_ids,
            "start_pos_ids": start_pos_ids,
            "sink": sink,
            "active_blocks_table": active_blocks_table,
            "append_active_mask": append_active_mask,
            "attn_out_shape": attn_out_shape,
            "attn_out_sb_shape": attn_out_sb_shape,
            "k_out_shape": k_out_shape,
            "cfg": cfg,
            "dtype": dtype,
            "lnc": lnc,
            "use_auto_alloc": use_auto_alloc,
            "DBG": DBG,
            "max_context_len": np.array([max_context_len_value], dtype=np.int32)
            if max_context_len_value is not None
            else None,
        }

    if input_transform is not None:
        _base_input_generator = input_generator

        def input_generator(test_config):
            return input_transform(_base_input_generator(test_config))

    def attn_tkg_torch_wrapper(
        q,
        k_active,
        v_active,
        k_prior,
        v_prior,
        mask,
        inv_freqs,
        rope_pos_ids,
        start_pos_ids,
        sink,
        active_blocks_table,
        append_active_mask,
        attn_out_shape,
        attn_out_sb_shape,
        k_out_shape,
        cfg: AttnTKGConfig,
        dtype,
        lnc,
        use_auto_alloc,
        DBG,
        max_context_len=None,
    ):
        out = torch.zeros(attn_out_shape, dtype=torch.float32)
        k_out = torch.zeros(k_out_shape, dtype=torch.float32) if cfg.fuse_rope else None

        DBG_TENSORS = None
        if DBG:
            qk_shape, _ = get_debug_tensor_shapes(P_MAX, cfg, lnc)
            reduced_shape = (cfg.bs, cfg.q_head, 1, cfg.s_active)
            DBG_QK = torch.zeros(qk_shape, dtype=torch.float32)
            DBG_QK_MAX = torch.zeros(reduced_shape, dtype=torch.float32)
            DBG_QK_EXP = torch.zeros(qk_shape, dtype=torch.float32)
            DBG_EXP_SUM = torch.zeros(reduced_shape, dtype=torch.float32)
            DBG_TENSORS = (DBG_QK, DBG_QK_MAX, DBG_QK_EXP, DBG_EXP_SUM)

            if is_block_kv:
                _, resize_factor = resize_cache_block_len_for_attention_tkg_kernel(
                    cfg.curr_sprior // cfg.block_len,
                    cfg.block_len,
                    lnc,
                    P_MAX,
                    cfg.bs,
                    cfg.q_head,
                    cfg.s_active,
                    full_sprior=cfg.full_sprior,
                    enable_fa_s_prior_tiling=cfg.enable_fa_s_prior_tiling,
                    fuse_rope=cfg.fuse_rope,
                )
                DBG_ACTIVE_TABLE = torch.zeros(
                    (P_MAX, active_blocks_table.shape[1] * resize_factor // P_MAX, cfg.bs),
                    dtype=torch.int32,
                )
                DBG_TENSORS = DBG_TENSORS + (DBG_ACTIVE_TABLE,)

        # input_generator hands the kernel the swap (bqh-major) mask [B, N, s_active, s_ctx] for swap
        # configs. attention_tkg_torch_ref only implements the canonical s_prior-major [s_ctx, B, N, s_active]
        # layout, so un-swap here.
        golden_mask = mask
        if not cfg.use_pos_id and is_qk_swapped(
            bs=cfg.bs,
            q_head=cfg.q_head,
            d_head=cfg.d_head,
            s_active=cfg.s_active,
            curr_sprior=cfg.curr_sprior,
            lnc=lnc,
            p_max=P_MAX,
            is_block_kv=is_block_kv,
            is_2byte_kv=sizeinbytes(kv_dtype) == 2,
            fp8_packed=cfg.fp8_packed,
            fuse_rope=cfg.fuse_rope,
        ):
            golden_mask = mask.permute(3, 0, 1, 2)  # [B, N, s_active, s_ctx] -> [s_ctx, B, N, s_active]

        out, k_out = attention_tkg_torch_ref[lnc](
            q=q,
            k_active=k_active,
            v_active=v_active,
            k_prior=k_prior,
            v_prior=v_prior,
            mask=golden_mask,
            out=out,
            cfg=cfg,
            sbm=None,
            inv_freqs=inv_freqs,
            rope_pos_ids=rope_pos_ids,
            start_pos_ids=start_pos_ids,
            sink=sink,
            active_blocks_table=active_blocks_table,
            k_out=k_out,
            DBG_TENSORS=DBG_TENSORS,
            max_context_len=max_context_len,
            active_mask=append_active_mask,
        )

        # These tensors are padded and have "don't care" values that are removed by this custom comparator
        def custom_debug_tensor_comparator(golden_tensor: npt.NDArray[Any], tensor_name: str):
            bs_n_prgs, bqs_size, bqs_tiles, bqs_tile_size = get_bqs_tile_parameters(P_MAX, cfg, lnc)

            class AttentionTkgValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    inference_output = inference_output.view(np.float32)
                    inference_output = inference_output.reshape(bs_n_prgs, bqs_tiles * bqs_tile_size)
                    inference_output = inference_output[:, :bqs_size]
                    inference_output = inference_output.reshape(golden_tensor.shape)
                    expected = golden_tensor.astype(np.float32)

                    self._print_with_log(f"Summary for {tensor_name}:")
                    passed = maxAllClose(
                        inference_output,
                        expected,
                        rtol=relative_tolerance,
                        atol=absolute_tolerance,
                        verbose=1,
                        logfile=self.logfile,
                    )

                    visualizer = TensorHistogram()
                    visualizer.print_full_comparison_report(
                        actual=inference_output,
                        expected=expected,
                        name=tensor_name,
                        atol=absolute_tolerance,
                        rtol=relative_tolerance,
                        passed=passed,
                        logfile=self.logfile,
                    )

                    return passed

            return CustomValidatorWithOutputTensorData(
                AttentionTkgValidator, np.ndarray((bs_n_prgs, bqs_tiles, bqs_tile_size), dtype=golden_tensor.dtype)
            )

        def skip_comparator(tensor_name: str, shape: tuple, dtype: np.dtype):
            """Create a comparator that always passes (skips validation)."""

            class SkipValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    self._print_with_log(f"SKIPPED: {tensor_name} (not validated for this configuration)")
                    return True

            return CustomValidatorWithOutputTensorData(SkipValidator, np.ndarray(shape, dtype=dtype))

        golds = {'golden_out': dt.static_cast(out.numpy(), dtype)}
        if cfg.fuse_rope:
            assert k_out is not None, "the fused-rope path produces a k_out tensor"
            golds['golden_k_out'] = dt.static_cast(k_out.numpy(), dtype)
        if DBG:
            DBG_QK_NP = DBG_QK.numpy()
            DBG_QK_MAX_NP = DBG_QK_MAX.numpy()
            DBG_QK_EXP_NP = DBG_QK_EXP.numpy()
            DBG_EXP_SUM_NP = DBG_EXP_SUM.numpy()

            # Determine if FA and batch tiling are used (affects which debug tensors are valid)
            s_prior_n_prgs = (
                lnc
                if is_s_prior_sharded(cfg.bs, cfg.q_head, cfg.s_active, cfg.curr_sprior, P_MAX, cfg.fuse_rope)
                else 1
            )
            bs_n_prgs = (
                lnc if is_batch_sharded(cfg.bs, cfg.q_head, cfg.s_active, cfg.curr_sprior, P_MAX, cfg.fuse_rope) else 1
            )
            s_prior_per_prg = cfg.curr_sprior // s_prior_n_prgs
            bs_per_nc = cfg.bs // bs_n_prgs
            use_fa, fa_tile_size = uses_flash_attention(cfg.enable_fa_s_prior_tiling, s_prior_per_prg)
            fa_tile_s_prior = fa_tile_size if use_fa else s_prior_per_prg
            use_bt, _ = uses_batch_tiling(
                bs_per_nc, cfg.q_head, cfg.s_active, fa_tile_s_prior, use_auto_alloc, dtype_size=sizeinbytes(dtype)
            )

            # DBG_QK is skipped when strided_mm1 + FA (complex K column remapping)
            # or strided_mm1 + batch tiling (batch and sprior tiles interleaved in QK buffer)
            if cfg.strided_mm1 and (use_fa or use_bt):
                golds['DBG_QK'] = skip_comparator('DBG_QK', DBG_QK_NP.shape, DBG_QK_NP.dtype)
            else:
                golds['DBG_QK'] = dt.static_cast(DBG_QK_NP, DBG_QK_NP.dtype)

            # DBG_QK_MAX is skipped when batch tiling
            # (BSQ tile layout differs between full-batch and per-tile)
            if use_bt:
                golds['DBG_QK_MAX'] = skip_comparator('DBG_QK_MAX', DBG_QK_MAX_NP.shape, DBG_QK_MAX_NP.dtype)
            else:
                golds['DBG_QK_MAX'] = custom_debug_tensor_comparator(DBG_QK_MAX_NP, 'DBG_QK_MAX')

            # DBG_QK_EXP is skipped when the kernel takes the online-softmax path (use_fa OR
            # sharded), because qk_io_type is computed against a per-tile/local max rather than
            # the global max; also skipped when strided_mm1 + batch tiling (same interleaving
            # issue as DBG_QK).
            online_softmax_enabled = use_fa or s_prior_n_prgs > 1
            if online_softmax_enabled or (cfg.strided_mm1 and use_bt):
                golds['DBG_QK_EXP'] = skip_comparator('DBG_QK_EXP', DBG_QK_EXP_NP.shape, DBG_QK_EXP_NP.dtype)
            else:
                golds['DBG_QK_EXP'] = dt.static_cast(DBG_QK_EXP_NP, dtype)

            # DBG_EXP_SUM is skipped when batch tiling (same BSQ tile layout issue as DBG_QK_MAX)
            if use_bt:
                golds['DBG_EXP_SUM'] = skip_comparator('DBG_EXP_SUM', DBG_EXP_SUM_NP.shape, DBG_EXP_SUM_NP.dtype)
            else:
                golds['DBG_EXP_SUM'] = custom_debug_tensor_comparator(DBG_EXP_SUM_NP, 'DBG_EXP_SUM')

            if is_block_kv:
                DBG_ACTIVE_TABLE_NP = DBG_ACTIVE_TABLE.numpy()
                golds['DBG_ACTIVE_TABLE'] = dt.static_cast(DBG_ACTIVE_TABLE_NP, np.int32)

        return golds

    def output_tensors(kernel_input):
        golden_output = {
            'golden_out': np.zeros(attn_out_shape, dtype),
        }
        if cfg.fuse_rope:
            golden_output['golden_k_out'] = np.zeros(k_out_shape, dtype)
        if DBG:
            qk_shape, reduced_shape = get_debug_tensor_shapes(P_MAX, cfg, lnc)
            golden_output['DBG_QK'] = np.zeros(qk_shape, dtype=np.float32)
            golden_output['DBG_QK_MAX'] = np.zeros(reduced_shape, dtype=np.float32)
            golden_output['DBG_QK_EXP'] = np.zeros(qk_shape, dtype)
            golden_output['DBG_EXP_SUM'] = np.zeros(reduced_shape, dtype=np.float32)
            if is_block_kv:
                _, resize_factor = resize_cache_block_len_for_attention_tkg_kernel(
                    cfg.curr_sprior // cfg.block_len,
                    cfg.block_len,
                    lnc,
                    P_MAX,
                    cfg.bs,
                    cfg.q_head,
                    cfg.s_active,
                    full_sprior=cfg.full_sprior,
                    enable_fa_s_prior_tiling=cfg.enable_fa_s_prior_tiling,
                    fuse_rope=cfg.fuse_rope,
                )
                golden_output['DBG_ACTIVE_TABLE'] = np.zeros(
                    (P_MAX, cfg.bs * cfg.curr_sprior * resize_factor // cfg.block_len // P_MAX),
                    dtype=np.int32,
                )
        return golden_output

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=attn_tkg_wrapper,
        torch_ref=torch_ref_wrapper(attn_tkg_torch_wrapper),
        kernel_input_generator=input_generator,
        output_tensor_descriptor=output_tensors,
    )
    # Record the kernel's own decision: on block KV a silent fallback to the overwrite differs from the
    # appending reference by less than tolerance, so only this catches an append run that did not append.
    derive_reason = tkg._append_active_kv_unsupported_reason
    derived_reasons: list = []

    def _record_reason(*args, **kwargs):
        derived_reasons.append(derive_reason(*args, **kwargs))
        return derived_reasons[-1]

    with mock.patch.object(tkg, "_append_active_kv_unsupported_reason", _record_reason):
        framework.run_test(
            test_config=None,
            compiler_args=compiler_args,
            inference_args=TKG_INFERENCE_ARGS,
            rtol=relative_tolerance,
            atol=absolute_tolerance,
            is_negative_test=is_negative_test_case,
        )
    if append_active_kv and not is_negative_test_case:
        assert derived_reasons and all(reason is None for reason in derived_reasons), (
            f"attention_tkg was asked for the append arm but did not take it: {derived_reasons}"
        )


def filter_invalid_tests(
    batch_size: int | None = None,
    q_head: int | None = None,
    s_active: int | None = None,
    s_prior: int | None = None,
    s_prior_full_multiple: int | None = None,
    d_head: int | None = None,
    block_len: int | None = None,
    tp_k_prior: bool | None = None,
    strided_mm1: bool | None = None,
    use_pos_id: bool | None = None,
    fuse_rope: bool | None = None,
    out_in_sb: bool | None = None,
    k_out_in_sb: bool | None = None,
    qk_in_sb: bool | None = None,
    dtype: str | None = None,
    sink: bool | None = None,
    fp8_kv: bool | None = None,
    fp8_packed: bool | None = None,
    sliding_window: int | None = None,
    lnc: int | None = None,
) -> FilterResult:
    # Memory concern restrictions
    if s_prior is not None and s_prior_full_multiple is not None:
        if s_prior_full_multiple * s_prior > MAX_S_PRIOR:
            return FilterResult.REDUNDANT

    # block_len constraints
    if block_len is not None and block_len != 0:
        if tp_k_prior is not None and not tp_k_prior:
            return FilterResult.INVALID
        if strided_mm1 is not None and strided_mm1:
            return FilterResult.INVALID
        if qk_in_sb is not None and not qk_in_sb:
            return FilterResult.INVALID

    # fuse_rope constraints
    if fuse_rope is not None and fuse_rope:
        if d_head is not None and d_head % 64 != 0:
            return FilterResult.INVALID
        if s_prior is not None and s_prior > 2**17:
            return FilterResult.INVALID
        if batch_size is not None and q_head is not None and s_active is not None:
            if batch_size * q_head * s_active > P_MAX:
                return FilterResult.INVALID

    # qk_in_sb constraints
    if qk_in_sb is not None and not qk_in_sb:
        if fuse_rope is not None and not fuse_rope:
            return FilterResult.INVALID

    # fp8_kv constraints
    if fp8_kv is not None and fp8_kv:
        if fuse_rope is not None and fuse_rope:
            return FilterResult.INVALID
        if qk_in_sb is not None and not qk_in_sb:
            return FilterResult.INVALID
        if dtype is not None and dtype == nl.float32:
            return FilterResult.INVALID

    # fp8_packed constraints
    if fp8_packed is not None and fp8_packed:
        if fp8_kv is not None and not fp8_kv:
            return FilterResult.INVALID
        if block_len is not None and block_len == 0:
            return FilterResult.INVALID

    # Partial combination, allow further exploration. The checks below build a full config,
    # so defer until every parameter they read is concrete.
    if (
        lnc is None
        or batch_size is None
        or q_head is None
        or s_active is None
        or s_prior is None
        or s_prior_full_multiple is None
        or d_head is None
        or block_len is None
        or tp_k_prior is None
        or strided_mm1 is None
        or use_pos_id is None
        or fuse_rope is None
        or out_in_sb is None
        or k_out_in_sb is None
        or qk_in_sb is None
        or fp8_packed is None
    ):
        return FilterResult.VALID

    # Full combination checks that need AttnTKGConfig
    cfg = AttnTKGConfig(
        bs=batch_size,
        q_head=q_head,
        s_active=s_active,
        curr_sprior=s_prior,
        full_sprior=s_prior_full_multiple * s_prior,
        d_head=d_head,
        block_len=block_len,
        tp_k_prior=tp_k_prior,
        use_pos_id=use_pos_id,
        fuse_rope=fuse_rope,
        out_in_sb=out_in_sb,
        k_out_in_sb=k_out_in_sb,
        qk_in_sb=qk_in_sb,
        strided_mm1=strided_mm1,
    )

    s_prior_n_prgs = (
        lnc if is_s_prior_sharded(cfg.bs, cfg.q_head, cfg.s_active, cfg.curr_sprior, P_MAX, cfg.fuse_rope) else 1
    )
    if (s_prior // s_prior_n_prgs) % P_MAX != 0:
        return FilterResult.INVALID

    s_prior_per_shard = s_prior // s_prior_n_prgs
    use_fa, fa_tile_size = uses_flash_attention(cfg.enable_fa_s_prior_tiling, s_prior_per_shard)

    if use_fa:
        last_tile_size = s_prior_per_shard % fa_tile_size
        if last_tile_size and last_tile_size < s_active:
            return FilterResult.INVALID

    if block_len != 0:
        if s_prior % (P_MAX * s_prior_n_prgs) != 0:
            return FilterResult.INVALID
        if use_fa:
            if fa_tile_size % P_MAX != 0 or last_tile_size % P_MAX != 0:
                return FilterResult.INVALID

        with open(os.devnull, 'w') as dev_null:
            with contextlib.redirect_stdout(dev_null):
                block_len, _ = resize_cache_block_len_for_attention_tkg_kernel(
                    num_blocks_per_batch=s_prior // block_len,
                    block_len=block_len,
                    lnc=lnc,
                    p_max=P_MAX,
                    bs=cfg.bs,
                    q_head=cfg.q_head,
                    s_active=cfg.s_active,
                    enable_fa_s_prior_tiling=cfg.enable_fa_s_prior_tiling,
                    fuse_rope=cfg.fuse_rope,
                )

        if fp8_packed and block_len < 2:
            return FilterResult.INVALID

    return FilterResult.VALID


# fmt: off
attention_tkg_fast_configs = [
    # #################### K Transpose ####################
    # # NKI Llama 76B Target slot 1
    [AttnTKGConfig(4, 1, 5, 1024, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 1536, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 3072, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 4608, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 7168, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 8704, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # NKI Llama 76B Target slot2
    [AttnTKGConfig(4, 1, 5, 14336, 24576, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 18432, 24576, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 22528, 24576, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 24576, 24576, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # NKI Llama 3.1 70B
    [AttnTKGConfig(4, 1, 5, 16384, 16384, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # NKI Llama 3.1 405B
    [AttnTKGConfig(4, 2, 7, 16384, 16384, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # NKI Smaller bucket sizes/prior sequence length
    [AttnTKGConfig(4, 2, 7, 256, 16384, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 2, 7, 512, 16384, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 2, 7, 1024, 16384, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 2, 7, 2048, 16384, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 2, 7, 4096, 16384, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # NKI d_head = 64
    [AttnTKGConfig(4, 2, 7, 512, 16384, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 3, 7, 16384, 16384, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 18432, 24576, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],

    #################### No K Transpose ####################
    # NKI Llama 76B Target slot 1
    [AttnTKGConfig(4, 1, 5, 1024, 10240, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 1536, 10240, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 3072, 10240, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 4608, 10240, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 7168, 10240, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 8704, 10240, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # NKI Llama 76B Target slot2
    [AttnTKGConfig(4, 1, 5, 14336, 24576, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 18432, 24576, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 22528, 24576, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 24576, 24576, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # NKI Llama 3.1 70B
    [AttnTKGConfig(4, 1, 5, 16384, 16384, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # NKI Llama 3.1 405B
    [AttnTKGConfig(4, 2, 7, 16384, 16384, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # NKI Smaller bucket sizes/prior sequence length
    [AttnTKGConfig(4, 2, 7, 256, 16384, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    pytest.param(AttnTKGConfig(4, 2, 7, 512, 16384, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(), marks=pytest.mark.fast),
    [AttnTKGConfig(4, 2, 7, 1024, 16384, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 2, 7, 2048, 16384, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 2, 7, 4096, 16384, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # NKI d_head = 64
    [AttnTKGConfig(4, 2, 7, 512, 16384, 64, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 3, 7, 16384, 16384, 64, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 64, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 18432, 24576, 64, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],

    #################### Input / output in SBUF ####################
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 0, qk_in_sb=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 0, use_pos_id=True, fuse_rope=True, qk_in_sb=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 0, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 0, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    pytest.param(AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 0, fuse_rope=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(), marks=pytest.mark.fast),

    #################### Sink ####################
    [AttnTKGConfig(8, 8, 1, 1024, 10240, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(128, 1, 1, 1024, 10240, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 4, 5, 1024, 10240, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(test_sink=True)],
    # Sink with fp32
    [AttnTKGConfig(8, 8, 1, 1024, 10240, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(dtype=nl.float32, test_sink=True)],
    [AttnTKGConfig(128, 1, 1, 1024, 10240, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(dtype=nl.float32, test_sink=True)],
    pytest.param(AttnTKGConfig(4, 4, 5, 1024, 10240, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(dtype=nl.float32, test_sink=True), marks=pytest.mark.fast),

    #################### LNC-shard on batch ####################
    # for s_prior < 256
    [AttnTKGConfig(8, 4, 4, 128, 256, 64, 0, tp_k_prior=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(32, 8, 1, 128, 256, 64, 0, tp_k_prior=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(128, 1, 1, 128, 256, 64, 0, qk_in_sb=True), AttnTKGTestParams(test_sink=True)],
    pytest.param(AttnTKGConfig(1, 1, 1, 128, 256, 64, 0, tp_k_prior=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(), marks=pytest.mark.fast),
    [AttnTKGConfig(16, 8, 1, 8192, 8192, 64, 0, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    # large batch (b*n*s>128)
    [AttnTKGConfig(4, 8, 7, 3072, 10240, 64, 0, tp_k_prior=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 8, 7, 128, 10240, 64, 0, tp_k_prior=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(64, 8, 1, 2048, 2048, 128, 0, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],

    #################### Block KV Tests ####################
    pytest.param(AttnTKGConfig(4, 1, 5, 8192, 8192, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True), marks=pytest.mark.fast),
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 8, 7, 4096, 10240, 64, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 8, 7, 3072, 10240, 64, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(64, 8, 1, 2048, 2048, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],

    # Block KV regression: n_sprior_tile=96 exercises n_sprior_tile-major HBM layout fix.
    # S shard, n_sprior_tile=96
    pytest.param(AttnTKGConfig(4, 1, 5, 12288, 12288, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True), marks=pytest.mark.fast),
    # S shard, n_sprior_tile=96 + SWA
    [AttnTKGConfig(4, 1, 5, 12288, 12288, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, sliding_window=128)],
    # B shard, n_sprior_tile=96
    [AttnTKGConfig(8, 8, 5, 12288, 12288, 64, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],

    #################### FP8 KV Cache Tests ####################
    # FP8 KV requires: fuse_rope=False, qk_in_sb=True
    [AttnTKGConfig(4, 1, 5, 1024, 10240, 128, 0, strided_mm1=False, qk_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(4, 1, 5, 8192, 8192, 128, 0, strided_mm1=False, qk_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(4, 2, 7, 4096, 16384, 128, 0, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    pytest.param(AttnTKGConfig(4, 1, 5, 1024, 10240, 128, 0, tp_k_prior=True, strided_mm1=False, qk_in_sb=True), AttnTKGTestParams(fp8_kv=True), marks=pytest.mark.fast),
    [AttnTKGConfig(4, 1, 5, 8192, 8192, 128, 0, tp_k_prior=True, strided_mm1=False, qk_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(4, 2, 7, 4096, 16384, 128, 0, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    # FP8 KV with Block KV
    [AttnTKGConfig(4, 1, 5, 8192, 8192, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(4, 8, 7, 4096, 10240, 64, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(1, 2, 5, 26624, 36896, 128, 32, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, enable_fa_s_prior_tiling=False), AttnTKGTestParams(fp8_kv=True)],
    # FP8 KV with Block KV large batch
    [AttnTKGConfig(128, 1, 1, 2048, 2048, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    # FP8 KV with Block KV, auto allocation and 64K cached tokens per core: the d-pair K load (fp8_dpair) on trn2.
    # With the pre-generated mask the active K is stitched into the last tile; with use_pos_id=True it is appended.
    pytest.param(AttnTKGConfig(64, 2, 4, 2048, 2048, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True, k_out_in_sb=False, out_in_sb=False), AttnTKGTestParams(fp8_kv=True, use_auto_alloc=True), marks=pytest.mark.fast(cases=[{"platform_target": Platforms.TRN2, "lnc": 1}, {"platform_target": Platforms.TRN3_A0, "lnc": 2}])),
    [AttnTKGConfig(64, 2, 4, 2048, 2048, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=False, out_in_sb=False), AttnTKGTestParams(fp8_kv=True, use_auto_alloc=True)],
    # Pre-generated mask, auto allocation, 2 batches x 1 q head and 9K prior positions per core at LNC2: the mask loads
    # by rows and is transposed on chip (_load_mask_rows_transposed) on trn2.
    pytest.param(AttnTKGConfig(2, 1, 1, 18432, 18432, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True), AttnTKGTestParams(use_auto_alloc=True), marks=pytest.mark.fast),
    # FP8 KV with Block KV fp8_packed
    [AttnTKGConfig(4, 1, 5, 8192, 8192, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True, fp8_packed=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(8, 8, 5, 4096, 4096, 64, 32, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True, fp8_packed=True), AttnTKGTestParams(fp8_kv=True)],
    # FP8 KV with Block KV fp8_packed d_head=64 - validates k_active stitching with position packing
    [AttnTKGConfig(4, 8, 4, 4096, 4096, 64, 64, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True, fp8_packed=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(16, 8, 4, 16384, 16384, 64, 64, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True, fp8_packed=True), AttnTKGTestParams(fp8_kv=True)],
    pytest.param(AttnTKGConfig(2, 8, 5, 256, 256, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True, fp8_packed=True), AttnTKGTestParams(fp8_kv=True, sliding_window=128), marks=[
        pytest.mark.fast,
        pytest.mark.keep_fast(
            reason="only fast LNC2 fp8_packed row batch-sharded solely by curr_sprior <= 2*p_max, "
            "keeping resized block_len >= 2",
            cases=[{"lnc": 2}],
        ),
    ]),
    # Pre-generated mask: no active mask, so the fp8_packed active KV is stitched over the window tail
    pytest.param(AttnTKGConfig(2, 8, 5, 256, 256, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True, fp8_packed=True), AttnTKGTestParams(fp8_kv=True), marks=pytest.mark.fast(cases=[{"lnc": 1}])),
    # Block KV Tests with gen_mask_tkg mask generation (use_pos_id=True)
    [AttnTKGConfig(4, 1, 5, 8192, 8192, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 8, 7, 4096, 10240, 64, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 8, 7, 3072, 10240, 64, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(64, 8, 1, 2048, 2048, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    # S shard, n_sprior_tile=96 (key bug config)
    [AttnTKGConfig(4, 1, 5, 12288, 12288, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],

    #################### Disable strided_mm1 tests ####################
    [AttnTKGConfig(4, 1, 5, 1024, 10240, 128, 0, tp_k_prior=True, strided_mm1=False, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 1536, 10240, 128, 0, tp_k_prior=True, strided_mm1=False, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 10, 5, 5376, 5376, 64, 0, strided_mm1=False, qk_in_sb=True), AttnTKGTestParams()],

    #################### Test sprior_sharding when s_active_bqh > 128####################
    [AttnTKGConfig(5, 7, 7, 24576, 24576, 64, 0, use_pos_id=True, qk_in_sb=True), AttnTKGTestParams(test_sink=True)],

    #################### QK-swap + SWA ####################
    pytest.param(AttnTKGConfig(4, 16, 8, 2048, 2048, 64, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True, fp8_packed=True), AttnTKGTestParams(fp8_kv=True, sliding_window=128), marks=pytest.mark.fast(cases=[{"lnc": 2}])),
    [AttnTKGConfig(4, 16, 8, 2048, 2048, 64, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True, fp8_packed=True), AttnTKGTestParams(fp8_kv=True, sliding_window=256)],

    #################### d_head = 256 (num_d_tiles=2, Qwen3.5 decode path) ####################
    # Flat KV, single active token
    [AttnTKGConfig(4, 1, 1, 2048, 2048, 256, 0, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    # Block KV, single active token (Qwen3.5 decode)
    pytest.param(AttnTKGConfig(4, 1, 1, 2048, 2048, 256, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(), marks=pytest.mark.fast(cases=[{"lnc": 1}])),
    # Block KV, speculative decode (s_active > 1)
    [AttnTKGConfig(4, 1, 5, 2048, 2048, 256, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],

    #################### d_head = 512 ####################
    # Flat KV with PE transpose (d_head > 128 requires PE transpose path, fuse_rope not supported)
    [AttnTKGConfig(4, 1, 1, 1024, 1024, 512, 0, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 1, 2048, 2048, 512, 0, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    # Block KV with d_head=512
    [AttnTKGConfig(4, 1, 1, 2048, 2048, 512, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    [AttnTKGConfig(1, 4, 1, 256, 256, 512, 128, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    # Block KV with d_head=512, small s_prior (triggers block resize), matches Gemma4 global layer config
    [AttnTKGConfig(1, 4, 1, 256, 256, 512, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True, k_out_in_sb=False, out_in_sb=False), AttnTKGTestParams()],
    # FP8 KV with d_head=512 (flat KV)
    [AttnTKGConfig(4, 1, 1, 1024, 1024, 512, 0, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    # FP8 KV with d_head=512 (block KV)
    [AttnTKGConfig(4, 1, 1, 2048, 2048, 512, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    # FP8 KV with d_head=512, TP=16-like (q_head=2, block KV, Gemma4 global + TP16)
    [AttnTKGConfig(1, 2, 1, 256, 256, 512, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True, k_out_in_sb=False, out_in_sb=False), AttnTKGTestParams(fp8_kv=True)],
    # FP8 KV with d_head=512, production-like (TP=16, BS=64, s_prior=1024, block_len=16)
    [AttnTKGConfig(64, 2, 1, 1024, 1024, 512, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True, k_out_in_sb=False, out_in_sb=False), AttnTKGTestParams(fp8_kv=True)],
    # Same, at TP=32 (q_head=1): s_active * q_head == 1 with out in HBM, which takes the
    # unit-stride output store instead of the permuted per-element strided store.
    pytest.param(AttnTKGConfig(64, 1, 1, 1024, 1024, 512, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True, k_out_in_sb=False, out_in_sb=False), AttnTKGTestParams(fp8_kv=True), marks=pytest.mark.fast(cases=[{"lnc": 2}])),
    # Same family with flat KV instead of block KV, and at bs == pmax, which is the upper bound
    # the unit-stride store is gated on (the transposed staging tile is [bs, d_head]).
    # Not fast: its branch coverage is a subset of the other fast configs.
    [AttnTKGConfig(4, 1, 1, 1024, 1024, 128, 0, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True, k_out_in_sb=False, out_in_sb=False), AttnTKGTestParams()],
    pytest.param(AttnTKGConfig(128, 1, 1, 1024, 1024, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True, k_out_in_sb=False, out_in_sb=False), AttnTKGTestParams(), marks=pytest.mark.fast(cases=[{"platform_target": Platforms.TRN2, "lnc": 2}])),

    #################### SWA (Sliding Window Attention) Tests ####################
    # SWA requires use_pos_id=True, sliding_window > 0
    # Flat KV strided
    [AttnTKGConfig(4, 1, 5, 1024, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(sliding_window=128)],
    [AttnTKGConfig(4, 1, 5, 1024, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(sliding_window=256)],
    [AttnTKGConfig(4, 2, 7, 2048, 16384, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(sliding_window=512)],
    [AttnTKGConfig(4, 1, 5, 4096, 16384, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(sliding_window=128)],
    # Flat KV non-strided
    [AttnTKGConfig(4, 1, 5, 1024, 10240, 128, 0, tp_k_prior=True, strided_mm1=False, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(sliding_window=128)],
    [AttnTKGConfig(4, 2, 7, 2048, 16384, 128, 0, tp_k_prior=True, strided_mm1=False, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(sliding_window=256)],
    # Block KV with SWA
    [AttnTKGConfig(4, 1, 5, 8192, 8192, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, sliding_window=128)],
    [AttnTKGConfig(4, 1, 5, 8192, 8192, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, sliding_window=256)],
    # SWA + sink
    [AttnTKGConfig(4, 8, 7, 4096, 10240, 64, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, sliding_window=128)],
    [AttnTKGConfig(4, 1, 5, 1024, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(test_sink=True, sliding_window=128)],
    # SWA + FP8 KV (requires fuse_rope=False, qk_in_sb=True)
    [AttnTKGConfig(4, 1, 5, 1024, 10240, 128, 0, strided_mm1=False, use_pos_id=True, qk_in_sb=True), AttnTKGTestParams(fp8_kv=True, sliding_window=128)],
    [AttnTKGConfig(4, 1, 5, 8192, 8192, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True, sliding_window=128)],
    # SWA + d_head=64
    [AttnTKGConfig(4, 2, 7, 1024, 16384, 64, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(sliding_window=128)],
    # SWA + large batch (batch-sharded)
    [AttnTKGConfig(4, 8, 7, 3072, 10240, 64, 0, tp_k_prior=True, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, sliding_window=256)],
    # SWA + flash attention (s_prior > 8K triggers FA tiling)
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(sliding_window=256)],
    [AttnTKGConfig(4, 1, 5, 10240, 10240, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(sliding_window=256)],

    #################### Debug tensor export (DBG_TENSORS) ####################
    # Exercises the DBG_TENSORS setup/store path on both lnc1 and lnc2.
    pytest.param(AttnTKGConfig(1, 1, 1, 256, 256, 64, 0, tp_k_prior=True, strided_mm1=False, qk_in_sb=True), AttnTKGTestParams(DBG=True), marks=pytest.mark.fast),

    #################### use_auto_alloc (compiler SBUF coloring allocator) ####################
    # Exercises the is_auto_alloc() row-tiling / DMA-batching / swapped-PV allocation paths.
    # s_prior=12288 (>=10240 for swapped-PV) is a real bucket size that runs in plain sim
    # (not in _LARGE_SHAPE_PATTERNS), unlike 8192/10240 which are sim-skipped.
    [AttnTKGConfig(4, 1, 5, 12288, 12288, 128, 0, qk_in_sb=True), AttnTKGTestParams(use_auto_alloc=True)],
    [AttnTKGConfig(4, 1, 5, 12288, 12288, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(use_auto_alloc=True)],
    [AttnTKGConfig(4, 8, 7, 12288, 12288, 64, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(use_auto_alloc=True)],
    # Swapped-PV path (_compute_swapped_pv_matmul_and_store): block-KV, out_in_sb, d_head=64,
    # block_len=16, s_active_qh=32, bs%4==0, curr_sprior>=10240.
    [AttnTKGConfig(4, 8, 4, 12288, 12288, 64, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(use_auto_alloc=True)],
]


# Long sequence length tests (test up to 512k to keep test time reasonable)
# Configs for the active-KV append, each run with the window FULL (prior content reaching curr_sprior),
# which the tail overwrite cannot serve. One config per code path.
def _isolate_append_boundary_v(inputs: dict) -> dict:
    """Zero V except at the append boundary, so the output IS the softmax weight on those slots.

    With the harness's inputs (V uniform in [0, 1)) a dropped key moves the output ~1e-4 relative, under
    tolerance. With V zeroed elsewhere, a dropped or misplaced active token takes the output to zero. For
    flat KV the last s_active prior slots are kept too, which also catches the prior tail being masked out;
    under block KV their addresses depend on the block table, so only the active side is isolated.
    """
    inputs = dict(inputs)
    cfg = inputs["cfg"]
    v_active = inputs["v_active"]
    v_prior = inputs["v_prior"]

    inputs["v_active"] = np.ones_like(v_active)
    v_prior_new = np.zeros_like(v_prior)
    if cfg.block_len == 0:
        # Flat KV: v_prior is [bs, 1, full_sprior, d], so the window tail is addressable directly. With
        # the active tokens also at 1.0, the output is (tail weight + active weight) and each mutation
        # removes one of the two terms.
        v_prior_new[:, :, cfg.curr_sprior - cfg.s_active : cfg.curr_sprior, :] = 1.0
    inputs["v_prior"] = v_prior_new
    if inputs["k_prior"].dtype == FP8_TEST_DTYPE:
        # The fp8 test range (+-240) makes the softmax one-hot on a random key, which V isolation cannot see.
        # Prior K 0 and active K 200/d_head give each active token a score near 100 (q ~ U[0, 1)), so the
        # output is the mean V of the active tokens a query sees; V = token index + 1 makes a dropped or
        # unmasked active token move that mean, and a max that leaves the active scores out overflows exp.
        inputs["k_prior"] = np.zeros(inputs["k_prior"].shape, dtype=np.float32).astype(FP8_TEST_DTYPE)
        inputs["k_active"] = np.full(inputs["k_active"].shape, 200.0 / cfg.d_head, dtype=np.float32).astype(FP8_TEST_DTYPE)
        token_v = np.arange(1, cfg.s_active + 1, dtype=np.float32)[None, None, :, None]
        inputs["v_active"] = np.broadcast_to(token_v, v_active.shape).astype(FP8_TEST_DTYPE)
    return inputs


attention_tkg_append_active_kv_configs = [
    # Llama3-70B TP32 decode dims per rank: bs 8 folded with one KV head, 2 q heads, block 32, BF16 KV.
    # effective block_len 4 at LNC2, so this is the PE-transpose K path.
    pytest.param(
        AttnTKGConfig(8, 2, 1, 1024, 1024, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
    ),
    # bs 1: batch cannot shard, so s_prior stays sharded with the fewest tiles per shard.
    pytest.param(
        AttnTKGConfig(1, 2, 1, 1024, 1024, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
    ),
    # effective block_len 8, which keeps use_dma_transpose on for the K load.
    pytest.param(
        AttnTKGConfig(4, 2, 1, 2048, 2048, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
    ),
    # Speculative decode. s_active > 1 is the case the old contract never covered even without CP.
    pytest.param(
        AttnTKGConfig(4, 2, 4, 1024, 1024, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
    ),
    # Pre-generated mask: `mask` is prior-only and the active mask arrives as its own input.
    pytest.param(
        AttnTKGConfig(4, 2, 1, 1024, 1024, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
        marks=pytest.mark.fast(cases=[{"use_auto_alloc": True}]),
    ),
    # d_head 64 reaches qk_row_tile_factor 2 under auto allocation, packing two K positions per column.
    pytest.param(
        AttnTKGConfig(4, 4, 1, 2048, 2048, 64, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
    ),
    # Attention sink. The sink is folded into the softmax max/sum once per FA tile (or once in finalize
    # when s_prior is sharded), and the appended tile is an extra s_prior tile INSIDE the last FA tile
    # rather than a new FA tile, so it must not disturb that. This config is what checks it.
    pytest.param(
        AttnTKGConfig(4, 1, 5, 1024, 1024, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(test_sink=True),
    ),
    # FP8 KV, unpacked. The appended tile takes k_active_sb straight as a matmul stationary and stages V
    # at the KV tile dtype, so the FP8 dequant-into-softmax-scale path has to still line up.
    pytest.param(
        AttnTKGConfig(4, 2, 1, 1024, 1024, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(fp8_kv=True),
    ),
    # 32k context: the ONLY config here that turns FA tiling on. uses_flash_attention needs the
    # per-shard s_prior above 8192, and s_prior is curr_sprior // sprior_n_prgs, so everything at or
    # below 16384 runs with num_fa_tiles == 1 and never exercises the appended tile living on the LAST
    # FA tile only, the buffer-size change on that tile shifting later allocations, cross-tile online
    # softmax, interleaved FA tiles, or the "Last FA tile size >= s_active" assert. A DCP rank at 32k
    # over CP2 sees 16384 locally, which is the case the flag exists for.
    pytest.param(
        AttnTKGConfig(1, 2, 1, 32768, 32768, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
    ),
    # Flat KV, non-strided MM1, spec decode: the prior tail is addressable, so this pins the in-kernel
    # mask-gating term as well as the active side.
    pytest.param(
        AttnTKGConfig(2, 2, 2, 512, 512, 128, 0, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
        marks=pytest.mark.fast(cases=[{"use_auto_alloc": True}]),
    ),
    # Packed FP8 with a sliding window, and batch-sharded rather than s_prior-sharded at LNC2. Covers
    # three things the configs above do not: the packed K layout, the SWA prior mask (which the append
    # must leave without an active section), and both NCs owning active tokens at once.
    pytest.param(
        AttnTKGConfig(2, 8, 5, 256, 256, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True, fp8_packed=True),
        AttnTKGTestParams(fp8_kv=True, sliding_window=128),
    ),
    # Strided-MM1 flat KV with fused RoPE: the flat layout attention_block_tkg emits.
    pytest.param(
        AttnTKGConfig(4, 1, 5, 1024, 2048, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True),
        AttnTKGTestParams(),
    ),
    # d_head 256: two d tiles in the appended MM1 and MM2.
    pytest.param(
        AttnTKGConfig(4, 1, 1, 2048, 2048, 256, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
    ),
    # QK-swap (Q stationary, K moving), spec decode: s_active_qh 32 fills one column tile per batch.
    pytest.param(
        AttnTKGConfig(8, 8, 4, 2048, 2048, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
        marks=pytest.mark.fast(cases=[{"lnc": 2, "use_auto_alloc": True}]),
    ),
    # QK-swap with packed columns: s_active_qh 8, so four batches share each 32-wide column tile.
    pytest.param(
        AttnTKGConfig(32, 8, 1, 1024, 1024, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
    ),
    # QK-swap with a pre-generated mask: active_mask goes (batch, head, query) on partitions, key on the free axis.
    pytest.param(
        AttnTKGConfig(8, 8, 4, 2048, 2048, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True),
        AttnTKGTestParams(),
    ),
    # QK-swap with packed FP8, d_head 64 row tiling and a sliding window.
    pytest.param(
        AttnTKGConfig(4, 16, 8, 2048, 2048, 64, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True, fp8_packed=True),
        AttnTKGTestParams(fp8_kv=True, sliding_window=128),
    ),
]


# Perf A/B pairs for append_active_kv. Both arms take identical dims, block table, mask kind and
# sequence_lengths, so the only difference between them is the appended s_prior tile. The append adds
# no HBM traffic (k_active/v_active are already in SBUF), so what these measure is whether the extra
# compute fits in the KV-DMA shadow of a bandwidth-bound decode.
attention_tkg_append_perf_configs = [
    # Llama3-70B TP32 / DCP2 decode at SL2048: the kernel sees cap_local 1024 per DCP rank.
    AttnTKGConfig(8, 2, 1, 1024, 1024, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
    # bs 1 is the worst relative case: batch cannot shard, so s_prior stays sharded with the fewest
    # tiles per shard and the appended tile is the largest fraction of the work.
    AttnTKGConfig(1, 2, 1, 1024, 1024, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
    # Twice the context: the appended tile is a smaller fraction, and effective block_len 8 keeps the
    # K load on the DMA-transpose path.
    AttnTKGConfig(8, 2, 1, 2048, 2048, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True),
]


attention_tkg_slow_configs = [
    # Without block KV (b_l=0), b=4, q=1
    [AttnTKGConfig(4, 1, 5, 16640, 16640, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 20480, 20480, 128, 0, strided_mm1=False, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 20480, 20480, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 82432, 82432, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 1, 5, 82432, 82432, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    [AttnTKGConfig(4, 1, 5, 82432, 82432, 128, 0, use_pos_id=True, qk_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(4, 1, 5, 262144, 262144, 128, 0, tp_k_prior=True, qk_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    # The RoPE modulo operation (`_modulo` function) loses precision for very large position IDs due to float32 catastrophic cancellation.
    # This leads to golden_k_out failing validation with ~5% error while golden_out still passes.
    # [AttnTKGConfig(4, 1, 5, 524288, 524288, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],
    # [AttnTKGConfig(4, 1, 5, 1048576, 1048576, 128, 0, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],

    # Without block KV (b_l=0), b=8, q=8 - includes 8192 (no FA) as baseline
    [AttnTKGConfig(8, 8, 5, 16384, 16384, 128, 0, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    [AttnTKGConfig(8, 8, 5, 16384, 16384, 128, 0, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(8, 8, 5, 16640, 16640, 128, 0, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    [AttnTKGConfig(8, 8, 5, 82432, 82432, 128, 0, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],
    [AttnTKGConfig(8, 8, 5, 82432, 82432, 128, 0, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(8, 8, 5, 262144, 262144, 128, 0, tp_k_prior=True, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams()],

    # With block KV (b_l=16), b=4, q=1
    [AttnTKGConfig(4, 1, 5, 16640, 16640, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 1, 5, 20480, 20480, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 1, 5, 82432, 82432, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 1, 5, 82432, 82432, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, fp8_kv=True)],
    [AttnTKGConfig(4, 1, 5, 82432, 82432, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, fuse_rope=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 1, 5, 524288, 524288, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, fp8_kv=True)],

    # With block KV (b_l=16), b=8, q=8
    [AttnTKGConfig(8, 8, 5, 16640, 16640, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, fp8_kv=True)],
    [AttnTKGConfig(8, 8, 5, 20480, 20480, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(8, 8, 5, 82432, 82432, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, fp8_kv=True)],
    [AttnTKGConfig(8, 8, 5, 82432, 82432, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(8, 8, 5, 262144, 262144, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],

    # few extra tests with s_p < s_p_f
    [AttnTKGConfig(4, 8, 7, 102400, 131072, 64, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 8, 7, 128, 131072, 64, 0, tp_k_prior=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(4, 2, 7, 102400, 131072, 128, 0, tp_k_prior=True, use_pos_id=True, fuse_rope=True), AttnTKGTestParams()],

    # very large BQS testing (fuse_rope not supported)
    [AttnTKGConfig(128, 4, 1, 8192, 8192, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(1024, 4, 1, 8192, 16384, 64, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(4, 128, 2, 8192, 8192, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(7, 128, 2, 8448, 8448, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(3, 59, 7, 4096, 4096, 64, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(256, 4, 1, 16640, 16640, 128, 16, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(128, 4, 1, 8192, 8192, 64, 0, tp_k_prior=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(1024, 4, 1, 8192, 16384, 128, 0, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(4, 128, 2, 8192, 8192, 128, 0, tp_k_prior=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(7, 128, 2, 8448, 8448, 128, 0, strided_mm1=False, qk_in_sb=True), AttnTKGTestParams(fp8_kv=True)],
    [AttnTKGConfig(3, 59, 7, 4096, 4096, 128, 0, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],
    [AttnTKGConfig(256, 4, 1, 16640, 16640, 64, 0, tp_k_prior=True, strided_mm1=False, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True)],

    # very large BQS + SWA (batch tiling + sliding window)
    [AttnTKGConfig(128, 4, 1, 8192, 8192, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(sliding_window=128)],
    [AttnTKGConfig(4, 128, 2, 8192, 8192, 128, 0, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(sliding_window=256)],
    [AttnTKGConfig(7, 128, 2, 8448, 8448, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True), AttnTKGTestParams(fp8_kv=True, sliding_window=128)],
    [AttnTKGConfig(3, 59, 7, 4096, 4096, 128, 0, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, sliding_window=256)],
    [AttnTKGConfig(256, 4, 1, 16640, 16640, 128, 16, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, k_out_in_sb=True, out_in_sb=True), AttnTKGTestParams(test_sink=True, sliding_window=128)],
]
# fmt: on


# Load model metadata for matching test configs to model names
@lru_cache(maxsize=1)
def _get_attention_tkg_metadata():
    return load_model_configs("test_attention_tkg")


_ABBREVS = {
    "batch_size": "bs",
    "s_prior_full_multiple": "s_pfm",
    "block_len": "blen",
    "tp_k_prior": "tp_kp",
    "strided_mm1": "smm1",
    "use_pos_id": "posid",
    "fuse_rope": "frope",
    "out_in_sb": "osb",
    "k_out_in_sb": "kosb",
    "qk_in_sb": "qksb",
    "fp8_packed": "fp8pk",
    "sliding_window": "swin",
}


@pytest_test_metadata(name="Attention TKG")
@pytest_marks(["attention", "tkg"])
@final
class TestAttentionTkgKernel:
    @pytest.mark.parametrize("lnc", [1, 2])
    @pytest.mark.parametrize("attn_cfg, test_cfg", attention_tkg_fast_configs, ids=cfg_repr)
    def test_attn_tkg_fast(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        attn_cfg: AttnTKGConfig,
        lnc: int,
        test_cfg: AttnTKGTestParams,
    ):
        compiler_args = CompilerArgs(logical_nc_config=lnc, platform_target=platform_target)
        run_attention_tkg_test(test_manager=test_manager, compiler_args=compiler_args, cfg=attn_cfg, **asdict(test_cfg))

    @pytest.mark.parametrize("use_auto_alloc", [False, True], ids=["manualalloc", "autoalloc"])
    @pytest.mark.parametrize("lnc", [1, 2])
    @pytest.mark.parametrize("attn_cfg, test_cfg", attention_tkg_append_active_kv_configs, ids=cfg_repr)
    def test_attn_tkg_append_active_kv(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        attn_cfg: AttnTKGConfig,
        test_cfg: AttnTKGTestParams,
        lnc: int,
        use_auto_alloc: bool,
    ):
        """The append on a full window, with V isolated at the append boundary.

        The reference appends, run_attention_tkg_test asserts the kernel derived the append too, and the
        isolated V makes a dropped or misplaced active token fail by far more than tolerance.
        """
        # sequence_lengths counts prior content + the active tokens, so this fills the window.
        compiler_args = CompilerArgs(logical_nc_config=lnc, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=attn_cfg,
            append_active_kv=True,
            sequence_lengths=[attn_cfg.curr_sprior + attn_cfg.s_active] * attn_cfg.bs,
            input_transform=_isolate_append_boundary_v,
            **asdict(replace(test_cfg, use_auto_alloc=use_auto_alloc)),
        )

    @pytest.mark.fast
    def test_attn_tkg_append_active_mask_rejected_when_append_unavailable(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        """A supplied active_mask on a config that cannot append (here: DBG_TENSORS) must fail at trace time.

        The caller's `mask` is then prior-only, so falling back to the tail overwrite would mask the active
        tokens with prior validity bits.
        """
        cfg = AttnTKGConfig(
            4, 2, 1, 1024, 1024, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=False, qk_in_sb=True
        )
        compiler_args = CompilerArgs(logical_nc_config=1, platform_target=platform_target)
        # The negative-test harness accepts any kernel validation error, so record which check failed.
        failed_checks: list = []
        real_kernel_assert = tkg.kernel_assert

        def _recording_kernel_assert(condition, error_text):
            if not condition:
                failed_checks.append(error_text)
            real_kernel_assert(condition, error_text)

        with mock.patch.object(tkg, "kernel_assert", _recording_kernel_assert):
            run_attention_tkg_test(
                test_manager=test_manager,
                compiler_args=compiler_args,
                cfg=cfg,
                append_active_kv=True,
                is_negative_test_case=True,
                **asdict(AttnTKGTestParams(DBG=True)),
            )
        assert any("active_mask was supplied" in text for text in failed_checks), (
            f"expected the active_mask rejection, got {failed_checks}"
        )

    @pytest.mark.parametrize("use_auto_alloc", [False, True], ids=["manualalloc", "autoalloc"])
    @pytest.mark.parametrize("append_active_kv", [False, True], ids=["overwrite", "append"])
    @pytest.mark.parametrize("attn_cfg", attention_tkg_append_perf_configs, ids=cfg_repr)
    def test_attn_tkg_append_active_kv_perf(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        attn_cfg: AttnTKGConfig,
        append_active_kv: bool,
        use_auto_alloc: bool,
    ):
        """Cost of append_active_kv, as the paired difference against the tail overwrite.

        Both arms run at sequence_lengths == curr_sprior, which the overwrite arm accepts and which
        leaves the append arm nothing extra to do, so the comparison isolates the appended tile rather
        than a different amount of live context. Read the cycle count and ActiveInferenceTime the
        metrics collector records; a single pair is not a result, so run the selection several times
        and compare the spread within an arm against the difference between arms.
        """
        compiler_args = CompilerArgs(logical_nc_config=2, platform_target=platform_target)
        # The kernel derives the append, so the overwrite arm is forced through its own fallback.
        force_overwrite = mock.patch.object(tkg, "_append_active_kv_unsupported_reason", return_value="overwrite arm")
        with contextlib.nullcontext() if append_active_kv else force_overwrite:
            run_attention_tkg_test(
                test_manager=test_manager,
                compiler_args=compiler_args,
                cfg=attn_cfg,
                append_active_kv=append_active_kv,
                sequence_lengths=[attn_cfg.curr_sprior] * attn_cfg.bs,
                **asdict(AttnTKGTestParams(use_auto_alloc=use_auto_alloc)),
            )

    def test_attn_tkg_unpacked_mixed32k8k_lnc2_d64_baseline(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        cfg = AttnTKGConfig(
            bs=16,
            q_head=8,
            s_active=1,
            curr_sprior=32768,
            full_sprior=32768,
            d_head=64,
            block_len=16,
            tp_k_prior=True,
            strided_mm1=False,
            use_pos_id=True,
            enable_fa_s_prior_tiling=True,
            qk_in_sb=True,
            k_out_in_sb=True,
            out_in_sb=True,
        )
        sequence_lengths = [32768] * 4 + [8192] * 4 + [32768] * 4 + [8192] * 4
        compiler_args = CompilerArgs(logical_nc_config=2, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            sequence_lengths=sequence_lengths,
            **asdict(AttnTKGTestParams()),
        )

    def test_attn_tkg_unpacked_gpt_oss_20b_tp8_util50_b8_h8_d64_sprior32k_block64(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        # GPT-OSS 20B has 64 Q heads and 8 KV heads globally. TP8 gives
        # this rank-local kernel 8 Q heads and one KV head, both at d_head=64.
        sequence_lengths: list[int] = list(GPT_OSS_20B_TP8_UTIL50_LENGTHS)
        cfg = AttnTKGConfig(
            bs=8,
            q_head=8,
            s_active=1,
            curr_sprior=32768,
            full_sprior=32768,
            d_head=64,
            block_len=64,
            tp_k_prior=True,
            strided_mm1=False,
            use_pos_id=True,
            enable_fa_s_prior_tiling=True,
            qk_in_sb=True,
            k_out_in_sb=True,
            out_in_sb=True,
        )
        compiler_args = CompilerArgs(logical_nc_config=2, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            sequence_lengths=sequence_lengths,
            **asdict(AttnTKGTestParams(test_sink=True)),
        )

    def test_attn_tkg_unpacked_gpt_oss_120b_tp8_util50_b8_h8_d64_sprior32k_block64(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        # GPT-OSS 120B also has 64 Q heads and 8 KV heads globally. TP8 gives
        # this rank-local kernel 8 Q heads and one KV head, both at d_head=64.
        sequence_lengths: list[int] = list(GPT_OSS_120B_TP8_UTIL50_LENGTHS)
        cfg = AttnTKGConfig(
            bs=8,
            q_head=8,
            s_active=1,
            curr_sprior=32768,
            full_sprior=32768,
            d_head=64,
            block_len=64,
            tp_k_prior=True,
            strided_mm1=False,
            use_pos_id=True,
            enable_fa_s_prior_tiling=True,
            qk_in_sb=True,
            k_out_in_sb=True,
            out_in_sb=True,
        )
        compiler_args = CompilerArgs(logical_nc_config=2, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            sequence_lengths=sequence_lengths,
            **asdict(AttnTKGTestParams(test_sink=True)),
        )

    def test_attn_tkg_unpacked_uniform16k_lnc2_d64_baseline(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        cfg = AttnTKGConfig(
            bs=16,
            q_head=8,
            s_active=1,
            curr_sprior=16384,
            full_sprior=16384,
            d_head=64,
            block_len=16,
            tp_k_prior=True,
            strided_mm1=False,
            use_pos_id=True,
            enable_fa_s_prior_tiling=True,
            qk_in_sb=True,
            k_out_in_sb=True,
            out_in_sb=True,
        )
        compiler_args = CompilerArgs(logical_nc_config=2, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            sequence_lengths=[16384] * 16,
            **asdict(AttnTKGTestParams()),
        )

    @pytest.mark.parametrize(
        "use_auto_alloc",
        [False, True],
        ids=["manualalloc", "autoalloc"],
    )
    @pytest.mark.parametrize(
        "case",
        UNPACKED_SWEEP_CASES,
        ids=[case["id"] for case in UNPACKED_SWEEP_CASES],
    )
    def test_attn_tkg_unpacked_packing_sweep(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        case,
        use_auto_alloc,
    ):
        self._run_unpacked_packing_sweep_case(
            test_manager,
            platform_target,
            case,
            use_auto_alloc=use_auto_alloc,
            fp8_packed=False,
        )

    @pytest.mark.parametrize(
        "case",
        FP8_PACKED_AUTO_ALLOC_UNPACKED_CASES,
        ids=[case["id"] for case in FP8_PACKED_AUTO_ALLOC_UNPACKED_CASES],
    )
    def test_attn_tkg_unpacked_fp8_packed_auto_alloc_sweep(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        case,
    ):
        self._run_unpacked_packing_sweep_case(
            test_manager,
            platform_target,
            case,
            use_auto_alloc=True,
            fp8_packed=True,
        )

    def _run_unpacked_packing_sweep_case(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        case,
        *,
        use_auto_alloc: bool,
        fp8_packed: bool,
    ):
        """Run one unpacked baseline shared by matching packed geometries.

        ``s_prior`` may exceed the longest request for fixed-capacity regression
        cases; otherwise the longest sequence defines the cache extent.
        """
        sequence_lengths = list(case["lengths"])
        s_prior = case.get("s_prior", max(sequence_lengths))
        cfg = AttnTKGConfig(
            bs=len(sequence_lengths),
            q_head=8,
            s_active=1,
            curr_sprior=s_prior,
            full_sprior=s_prior,
            d_head=64,
            block_len=64,
            tp_k_prior=True,
            strided_mm1=False,
            use_pos_id=True,
            enable_fa_s_prior_tiling=True,
            qk_in_sb=True,
            k_out_in_sb=True,
            out_in_sb=True,
            fp8_packed=fp8_packed,
        )
        compiler_args = CompilerArgs(logical_nc_config=2, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=cfg,
            sequence_lengths=sequence_lengths,
            **asdict(AttnTKGTestParams(fp8_kv=fp8_packed, use_auto_alloc=use_auto_alloc)),
        )

    @pytest.mark.parametrize(
        "attn_cfg, test_cfg",
        [
            pytest.param(
                *params,
                id=f"{MODEL_TEST_TYPE}_{cfg_repr(params[0])}_{cfg_repr(params[1] if len(params) > 1 else AttnTKGTestParams())}",
            )
            for params in attention_tkg_model_configs
        ],
    )
    def test_attn_tkg_model(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        collector: IMetricsCollector,
        attn_cfg: AttnTKGConfig,
        test_cfg: AttnTKGTestParams,
    ):
        test_metadata_key = {
            "bs": attn_cfg.bs,
            "q_h": attn_cfg.q_head,
            "s_a": attn_cfg.s_active,
            "s_p": attn_cfg.curr_sprior,
            "s_p_full": attn_cfg.full_sprior,
            "d_h": attn_cfg.d_head,
        }
        collector.match_and_add_metadata_dimensions(test_metadata_key, _get_attention_tkg_metadata())

        compiler_args = CompilerArgs(platform_target=platform_target)
        run_attention_tkg_test(test_manager=test_manager, compiler_args=compiler_args, cfg=attn_cfg, **asdict(test_cfg))

    @pytest.mark.parametrize(
        "attn_cfg, test_cfg",
        attention_tkg_slow_configs,
        ids=cfg_repr,
    )
    def test_attn_tkg_slow(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        attn_cfg: AttnTKGConfig,
        test_cfg: AttnTKGTestParams,
    ):
        compiler_args = CompilerArgs(platform_target=platform_target)
        run_attention_tkg_test(test_manager=test_manager, compiler_args=compiler_args, cfg=attn_cfg, **asdict(test_cfg))

    @pytest.mark.coverage_parametrize(
        batch_size=BoundedRange(generate_pow_range(1, MAX_B, 3, pow_lag=2, base=3) + [MAX_B], boundary_values=[]),
        q_head=BoundedRange(generate_pow_range(1, MAX_Q_HEAD, pow_lag=2), boundary_values=[]),
        s_active=BoundedRange([i + 1 for i in range(MAX_S_ACTIVE)], boundary_values=[]),
        s_prior=BoundedRange(
            [128, 256] + generate_pow_range(256, MAX_S_PRIOR, 256, pow_lag=3)[1::2], boundary_values=[127]
        ),  # Do not test 0 because breaks mask generation assignment due to s_active > s_prior
        s_prior_full_multiple=BoundedRange([1, 1.5, 2], boundary_values=[]),
        d_head=BoundedRange([32, 64, 128], boundary_values=[129]),
        block_len=BoundedRange([0, 32], boundary_values=[]),  # Do not test -1 because breaks reshapes
        tp_k_prior=[True, False],
        strided_mm1=[True, False],
        use_pos_id=[True, False],
        fuse_rope=[True, False],
        out_in_sb=[True, False],
        k_out_in_sb=[True, False],
        qk_in_sb=[True, False],
        dtype=[nl.bfloat16, nl.float32],
        sink=[True, False],
        fp8_kv=[True, False],
        fp8_packed=[True, False],
        sliding_window=BoundedRange([0, 128, 256], boundary_values=[]),
        lnc=BoundedRange([1, 2], boundary_values=[]),
        coverage="pairs",
        filter=filter_invalid_tests,
        enable_automatic_boundary_tests=True,
        enable_invalid_combination_tests=True,
        abbrev=_ABBREVS,
    )
    def test_attn_tkg_sweep(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch_size: int,
        q_head: int,
        s_active: int,
        s_prior: int,
        s_prior_full_multiple: int,
        d_head: int,
        block_len: int,
        tp_k_prior: bool,
        strided_mm1: bool,
        use_pos_id: bool,
        fuse_rope: bool,
        out_in_sb: bool,
        k_out_in_sb: bool,
        qk_in_sb: bool,
        dtype: str,
        sink: bool,
        fp8_kv: bool,
        fp8_packed: bool,
        sliding_window: int,
        lnc: int,
        is_negative_test_case: bool,
    ):
        cfg = AttnTKGConfig(
            bs=batch_size,
            q_head=q_head,
            s_active=s_active,
            curr_sprior=s_prior,
            full_sprior=int(s_prior * s_prior_full_multiple),
            d_head=d_head,
            block_len=block_len,
            tp_k_prior=tp_k_prior,
            strided_mm1=strided_mm1,
            use_pos_id=use_pos_id,
            fuse_rope=fuse_rope,
            out_in_sb=out_in_sb,
            k_out_in_sb=k_out_in_sb,
            qk_in_sb=qk_in_sb,
            fp8_packed=fp8_packed,
        )

        compiler_args = CompilerArgs(logical_nc_config=lnc, platform_target=platform_target)
        try:
            run_attention_tkg_test(
                test_manager=test_manager,
                compiler_args=compiler_args,
                cfg=cfg,
                dtype=dtype,
                test_sink=sink,
                fp8_kv=fp8_kv,
                sliding_window=sliding_window,
                is_negative_test_case=is_negative_test_case,
            )
        except Exception:
            # Collecting sweep tests takes a long time.
            # During development, copy failing parametrizations into manual tests and disable sweep test collection.
            print(
                f"Failed test, manual test vector: {print_test_config(cfg, AttnTKGTestParams(dtype=dtype, test_sink=sink, fp8_kv=fp8_kv, sliding_window=sliding_window))}"
            )
            raise


# fmt: off
attention_tkg_dynamic_fa_configs = [
    # Dynamic FA early exit tests: [AttnTKGConfig, max_context_len]
    # 1 tile (dynamic loop runs 0 iterations, only static last tile)
    pytest.param(AttnTKGConfig(1, 8, 1, 131072, 131072, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 4096, marks=pytest.mark.fast),
    # Full (no skip, exercises dynamic loop with all tiles)
    [AttnTKGConfig(1, 8, 1, 131072, 131072, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 131072],
    # Partial (between 16k and 32k)
    [AttnTKGConfig(1, 8, 1, 131072, 131072, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 24576],
    # 64K (skips ~half the tiles)
    [AttnTKGConfig(1, 8, 1, 131072, 131072, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 65536],
    # Odd values (not tile-aligned, tests ceil behavior)
    [AttnTKGConfig(1, 8, 1, 131072, 131072, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 16385],
    pytest.param(AttnTKGConfig(1, 8, 1, 131072, 131072, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 30000, marks=pytest.mark.fast(cases=[{"lnc": 2}])),
    # bs=2 variants
    [AttnTKGConfig(2, 8, 1, 131072, 131072, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 4096],
    [AttnTKGConfig(2, 8, 1, 131072, 131072, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 24576],
    [AttnTKGConfig(2, 8, 1, 131072, 131072, 128, 32, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 131072],
    # block_len > 64: the block table is resized, and each dynamic tile must read its own blocks
    pytest.param(AttnTKGConfig(1, 8, 1, 131072, 131072, 128, 128, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 24576, marks=pytest.mark.fast(cases=[{"lnc": 1}])),
    [AttnTKGConfig(2, 8, 1, 131072, 131072, 128, 128, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 65536],
    [AttnTKGConfig(1, 8, 1, 131072, 131072, 128, 256, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 30000],
    [AttnTKGConfig(2, 8, 1, 131072, 131072, 128, 256, tp_k_prior=True, strided_mm1=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True), 131072],
]
# fmt: on


def _dynamic_fa_cfg_repr(val):
    """Generate test ID for dynamic FA config parameter."""
    if isinstance(val, AttnTKGConfig):
        return cfg_repr(val)
    return f"mcl_{val}"


class TestAttentionTkgDynamicFA:
    @pytest.mark.parametrize("lnc", [1, 2])
    @pytest.mark.parametrize("attn_cfg, max_context_len", attention_tkg_dynamic_fa_configs, ids=_dynamic_fa_cfg_repr)
    def test_attn_tkg_dynamic_fa(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        attn_cfg: AttnTKGConfig,
        max_context_len: int,
        lnc: int,
    ):
        compiler_args = CompilerArgs(logical_nc_config=lnc, platform_target=platform_target)
        run_attention_tkg_test(
            test_manager=test_manager,
            compiler_args=compiler_args,
            cfg=attn_cfg,
            dtype=nl.bfloat16,
            test_sink=False,
            fp8_kv=True,
            sliding_window=0,
            max_context_len_value=max_context_len,
        )
