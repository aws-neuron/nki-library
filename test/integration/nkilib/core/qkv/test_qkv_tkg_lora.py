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

"""Per-token LoRA on the qkv_tkg kernel (decode).

Each token t adds norm(hidden)[t] @ {q,k,v}_A[a_t] @ qkv_B[a_t] at its q/k/v columns. The LoRA
weights are scaled so the delta is a large fraction of the output, and each test asserts that,
so a wrong or dropped delta (or one computed from the un-normalized input) fails the comparison.
"""

from typing import Optional, cast

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.core.qkv.qkv import qkv as qkv_dispatch
from nkilib.core.qkv.qkv_tkg import qkv_tkg
from nkilib.core.qkv.qkv_tkg_torch import qkv_tkg_torch_ref
from nkilib.core.subkernels.norm_torch_dispatch import norm_name2func_torch
from nkilib.core.utils.common_types import NormType, QKVOutputLayout

from test.integration.nkilib.utils.tensor_generators import static_cast
from test.utils.common_dataclasses import TKG_INFERENCE_ARGS, CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Std of the LoRA A/B entries: makes the delta comparable to the base output for H = 1024.
LORA_SCALE = 0.08
# Minimum relative size of the LoRA delta in the golden output.
MIN_DELTA_FRACTION = 0.1


@nki.jit
def qkv_tkg_lora_wrapper(
    hidden: nl.NkiTensor,
    qkv_w: nl.NkiTensor,
    norm_w: Optional[nl.NkiTensor],
    norm_type: NormType,
    qkv_bias: Optional[nl.NkiTensor],
    d_head: int,
    num_q_heads: int,
    num_kv_heads: int,
    output_layout: QKVOutputLayout,
    output_in_sbuf: bool,
    use_dispatch: bool,
    lora_q_A: Optional[nl.NkiTensor] = None,
    lora_k_A: Optional[nl.NkiTensor] = None,
    lora_v_A: Optional[nl.NkiTensor] = None,
    lora_qkv_B: Optional[nl.NkiTensor] = None,
    adapter_ids: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """Run qkv_tkg (or the qkv dispatcher) and return the output in HBM.

    SBUF output, as attention_block_tkg uses, is copied to HBM as [B, S, I].
    """
    B, S, _ = hidden.shape
    I = qkv_w.shape[1]
    if use_dispatch:
        out = qkv_dispatch(
            input=hidden,
            fused_qkv_weights=qkv_w,
            output_layout=output_layout,
            bias=qkv_bias,
            fused_norm_type=norm_type,
            gamma_norm_weights=norm_w,
            norm_eps=1e-6,
            d_head=d_head,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            store_output_in_sbuf=output_in_sbuf,
            lora_q_A=lora_q_A,
            lora_k_A=lora_k_A,
            lora_v_A=lora_v_A,
            lora_qkv_B=lora_qkv_B,
            adapter_ids=adapter_ids,
        )
    else:
        # Without fused_add, qkv_tkg returns a single tensor.
        out = cast(
            nl.NkiTensor,
            qkv_tkg(
                hidden=hidden,
                qkv_w=qkv_w,
                norm_w=norm_w,
                d_head=d_head,
                num_kv_heads=num_kv_heads,
                num_q_heads=num_q_heads,
                output_layout=output_layout,
                eps=1e-6,
                norm_type=norm_type,
                output_in_sbuf=output_in_sbuf,
                qkv_bias=qkv_bias,
                lora_q_A=lora_q_A,
                lora_k_A=lora_k_A,
                lora_v_A=lora_v_A,
                lora_qkv_B=lora_qkv_B,
                adapter_ids=adapter_ids,
            ),
        )
    if output_in_sbuf:
        out_hbm = nl.ndarray((B * S, I), dtype=out.dtype, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out_hbm, src=out)
        return out_hbm.reshape((B, S, I))
    return out


def qkv_tkg_lora_wrapper_ref(
    hidden,
    qkv_w,
    norm_w,
    norm_type,
    qkv_bias,
    d_head,
    num_q_heads,
    num_kv_heads,
    output_layout,
    output_in_sbuf,
    use_dispatch,  # noqa: ARG001 - same math either way
    lora_q_A=None,
    lora_k_A=None,
    lora_v_A=None,
    lora_qkv_B=None,
    adapter_ids=None,
):
    """Torch ref matching qkv_tkg_lora_wrapper (SBUF output is copied to HBM as BSD)."""
    return qkv_tkg_torch_ref(
        hidden=hidden,
        qkv_w=qkv_w,
        norm_w=norm_w,
        d_head=d_head,
        num_kv_heads=num_kv_heads,
        num_q_heads=num_q_heads,
        output_layout=QKVOutputLayout.BSD if output_in_sbuf else output_layout,
        eps=1e-6,
        norm_type=norm_type,
        qkv_bias=qkv_bias,
        lora_q_A=lora_q_A,
        lora_k_A=lora_k_A,
        lora_v_A=lora_v_A,
        lora_qkv_B=lora_qkv_B,
        adapter_ids=adapter_ids,
    )


def _build_inputs(
    batch,
    seqlen,
    hidden,
    n_q_heads,
    n_kv_heads,
    d_head,
    num_slots,
    rank,
    norm_type,
    output_layout,
    output_in_sbuf,
    with_bias,
    separate_kv_A=True,
    use_dispatch=False,
    seed=42,
):
    """Random bf16 inputs; slot 0 is the all-zero base adapter and the ids cover slot 0."""
    rng = np.random.default_rng(seed)
    I = (n_q_heads + 2 * n_kv_heads) * d_head
    BxS = batch * seqlen

    def bf16(x):
        return static_cast(np.asarray(x, dtype=np.float32), nl.bfloat16)

    def lora(shape):
        t = rng.standard_normal(shape).astype(np.float32) * LORA_SCALE
        t[0] = 0.0
        return bf16(t)

    # A non-unit input scale makes the normalized and raw inputs differ.
    hidden_t = rng.standard_normal((batch, seqlen, hidden)) * 3.0
    return {
        "hidden": bf16(hidden_t),
        "qkv_w": bf16(rng.standard_normal((hidden, I)) / np.sqrt(hidden)),
        "norm_w": bf16(1.0 + 0.1 * rng.standard_normal((1, hidden))) if norm_type == NormType.RMS_NORM else None,
        "norm_type": norm_type,
        "qkv_bias": bf16(rng.standard_normal((1, I))) if with_bias else None,
        "d_head": d_head,
        "num_q_heads": n_q_heads,
        "num_kv_heads": n_kv_heads,
        "output_layout": output_layout,
        "output_in_sbuf": output_in_sbuf,
        "use_dispatch": use_dispatch,
        "lora_q_A": lora((num_slots, hidden, rank)),
        "lora_k_A": lora((num_slots, hidden, rank)) if separate_kv_A else None,
        "lora_v_A": lora((num_slots, hidden, rank)) if separate_kv_A else None,
        "lora_qkv_B": lora((num_slots, rank, I)),
        "adapter_ids": np.array([[t % num_slots] for t in range(BxS)], dtype=np.int32),
    }


def _ref_out(kernel_input):
    return torch_ref_wrapper(qkv_tkg_lora_wrapper_ref)(**kernel_input)["out"].astype(np.float32)


def _assert_delta_is_significant(kernel_input):
    """Guard against a weak test: the LoRA delta must be a sizeable part of the golden output."""
    with_lora = _ref_out(kernel_input)
    lora_keys = ("lora_q_A", "lora_k_A", "lora_v_A", "lora_qkv_B", "adapter_ids")
    without_lora = _ref_out({**kernel_input, **dict.fromkeys(lora_keys)})
    fraction = np.linalg.norm(with_lora - without_lora) / np.linalg.norm(with_lora)
    assert fraction > MIN_DELTA_FRACTION, f"LoRA delta is only {fraction:.3f} of the output"  # noqa: S101


# batch, seqlen, hidden, n_q_heads, n_kv_heads, d_head, num_slots, rank, norm, layout, in_sbuf, bias, dispatch
_RMS, _NO = NormType.RMS_NORM, NormType.NO_NORM
_BSD, _NBSD = QKVOutputLayout.BSD, QKVOutputLayout.NBSd
LORA_CONFIGS = [
    # attention_block_tkg's call: RMS norm, SBUF output, through the qkv dispatcher.
    [8, 1, 1024, 4, 1, 128, 4, 16, _RMS, _BSD, True, False, True],
    [8, 1, 1024, 4, 1, 128, 4, 16, _NO, _BSD, True, False, True],
    # qkv_tkg directly, HBM output in both layouts, with bias.
    [4, 2, 1024, 2, 2, 64, 4, 16, _RMS, _BSD, False, True, False],
    [4, 2, 1024, 2, 2, 64, 4, 16, _NO, _NBSD, False, False, False],
    # More non-base slots than tokens: per-token routing instead of the slot path.
    [2, 1, 1024, 4, 1, 128, 8, 16, _RMS, _BSD, True, False, False],
    # Rank above 128.
    [4, 1, 1024, 2, 1, 128, 4, 160, _RMS, _BSD, False, False, False],
    # H = 3072 takes the I-column-tiled projection.
    [8, 1, 3072, 2, 1, 128, 4, 16, _RMS, _BSD, True, False, False],
    # qkv dispatcher, decode batch above 128 tokens: base projection in qkv_cte, per-token delta in blocks.
    [200, 1, 1024, 4, 1, 128, 5, 16, _NO, _BSD, False, False, True],
    # The same with packed rank-64 slots, a partial last block and bias.
    [3, 50, 1024, 2, 1, 128, 7, 64, _NO, _BSD, False, True, True],
]

# Fast cells; the other cells run in the full suite only.
# Keyed by test id without the platform: the config values, then lnc.
_FAST_CELLS = {
    "2-1-1024-4-1-128-8-16-NormType.RMS_NORM-QKVOutputLayout.BSD-True-False-False-2",
    "4-2-1024-2-2-64-4-16-NormType.NO_NORM-QKVOutputLayout.NBSd-False-False-False-2",
    "4-2-1024-2-2-64-4-16-NormType.RMS_NORM-QKVOutputLayout.BSD-False-True-False-1",
    "8-1-1024-4-1-128-4-16-NormType.NO_NORM-QKVOutputLayout.BSD-True-False-True-1",
    "8-1-3072-2-1-128-4-16-NormType.RMS_NORM-QKVOutputLayout.BSD-True-False-False-1",
    "200-1-1024-4-1-128-5-16-NormType.NO_NORM-QKVOutputLayout.BSD-False-False-True-2",
}


def _cells(configs: list[list]) -> list:
    """Each config at lnc 1 and 2, fast-marked when its id is in _FAST_CELLS."""
    params = []
    for config in configs:
        for lnc in (1, 2):
            cell_id = "-".join(map(str, (*config, lnc)))
            fast = cell_id in _FAST_CELLS
            params.append(pytest.param(*config, lnc, marks=pytest.mark.fast) if fast else pytest.param(*config, lnc))
    return params


@pytest.mark.platforms(exclude=[Platforms.TRN1])
@pytest.mark.parametrize(
    "batch, seqlen, hidden, n_q_heads, n_kv_heads, d_head, num_slots, rank, norm_type, output_layout, "
    "output_in_sbuf, with_bias, use_dispatch, lnc",
    _cells(LORA_CONFIGS),
)
def test_qkv_tkg_lora(
    test_manager: Orchestrator,
    platform_target: Platforms,
    lnc: int,
    batch: int,
    seqlen: int,
    hidden: int,
    n_q_heads: int,
    n_kv_heads: int,
    d_head: int,
    num_slots: int,
    rank: int,
    norm_type: NormType,
    output_layout: QKVOutputLayout,
    output_in_sbuf: bool,
    with_bias: bool,
    use_dispatch: bool,
):
    kernel_input = _build_inputs(
        batch,
        seqlen,
        hidden,
        n_q_heads,
        n_kv_heads,
        d_head,
        num_slots,
        rank,
        norm_type,
        output_layout,
        output_in_sbuf,
        with_bias,
        use_dispatch=use_dispatch,
    )
    _assert_delta_is_significant(kernel_input)
    golden_shape = _ref_out(kernel_input).shape

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=qkv_tkg_lora_wrapper,
        torch_ref=torch_ref_wrapper(qkv_tkg_lora_wrapper_ref),
        kernel_input_generator=lambda test_config: kernel_input,
        output_tensor_descriptor=lambda ki: {"out": np.zeros(golden_shape, dtype=nl.bfloat16)},
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
        rtol=2e-2,
        atol=2e-2,
        inference_args=TKG_INFERENCE_ARGS,
    )


@pytest.mark.parametrize("norm_type", [NormType.RMS_NORM, NormType.NO_NORM])
@pytest.mark.parametrize("separate_kv_A", [True, False])
def test_qkv_tkg_lora_torch_ref_matches_merged_weights(norm_type: NormType, separate_kv_A: bool):
    """The torch ref's delta equals projecting each normalized token with W + A[a] @ B[a] per window."""
    kernel_input = _build_inputs(
        4, 2, 1024, 2, 2, 64, 4, 16, norm_type, QKVOutputLayout.BSD, False, True, separate_kv_A=separate_kv_A
    )
    got = _ref_out(kernel_input)

    f32 = lambda name: torch.from_numpy(kernel_input[name].astype(np.float32))  # noqa: E731
    hidden = f32("hidden")
    B, S, H = hidden.shape
    if norm_type == NormType.RMS_NORM:
        hidden = norm_name2func_torch[norm_type](hidden, f32("norm_w"), eps=1e-6, norm_b=None, hidden_actual=None)
    x = hidden.reshape(B * S, H)
    W = f32("qkv_w")
    A_q = f32("lora_q_A")
    A_k = f32("lora_k_A") if separate_kv_A else A_q
    A_v = f32("lora_v_A") if separate_kv_A else A_q
    B_qkv = f32("lora_qkv_B")
    q_out = kernel_input["num_q_heads"] * kernel_input["d_head"]
    kv_out = kernel_input["num_kv_heads"] * kernel_input["d_head"]
    ids = kernel_input["adapter_ids"].reshape(-1)
    rows = []
    for t in range(B * S):
        a = ids[t]
        W_eff = W.clone()
        for A, lo, hi in ((A_q, 0, q_out), (A_k, q_out, q_out + kv_out), (A_v, q_out + kv_out, q_out + 2 * kv_out)):
            W_eff[:, lo:hi] += A[a] @ B_qkv[a][:, lo:hi]
        rows.append(x[t] @ W_eff)
    expected = (torch.stack(rows) + f32("qkv_bias")).reshape(B, S, -1)
    np.testing.assert_allclose(got, expected.numpy(), rtol=1e-4, atol=1e-3)
