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

"""``mla_decode_q_kv_up`` launched at LNC2, as the decode gigakernel runs it, against an HF-layout reference."""

import ml_dtypes
import numpy as np
import pytest
import torch

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.test_mla_proj_utils import (
    KV_LORA,
    KV_ROW,
    P_MAX,
    Q_LORA,
    QK_NOPE,
    QK_ROPE,
    rand,
    rope_tables,
)
from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.test_mla_q_kv_up import (
    q_kv_up_published,
)
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework
from test.utils.unit_test_framework import torch_ref_wrapper

_NON_TRN2 = list(set(Platforms) - {Platforms.TRN2})
_TOKENS = 2
_HEADS = 2


def _bf16_golden(_rank_id: int, golden: dict) -> dict:
    """Match the kernel ABI: Torch BF16 becomes float32 when converted through NumPy."""
    return {key: np.asarray(value, dtype=ml_dtypes.bfloat16) for key, value in golden.items()}


def _hf_halfsplit_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Independent HF contract: read interleaved pairs and concatenate rotated lane halves."""
    even = x[..., 0::2]
    odd = x[..., 1::2]
    return torch.cat((even * cos - odd * sin, odd * cos + even * sin), dim=-1)


def _rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """Independent fp32-accumulating RMSNorm used by the exact-layout device golden."""
    input_dtype = x.dtype
    x_f32 = x.float()
    return (x_f32 * torch.rsqrt(x_f32.square().mean(-1, keepdim=True) + eps) * gamma.float()).to(input_dtype)


def _mla_decode_q_kv_up_hf_layout_ref(
    q_latent: torch.Tensor,
    kv_row: torch.Tensor,
    q_norm_w: torch.Tensor,
    kv_norm_w: torch.Tensor,
    wq_b: torch.Tensor,
    q_absorb_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    norm_eps: float = 1e-6,
    query_in_sbuf: bool = False,
) -> dict[str, torch.Tensor]:
    """Independent degree-1 golden for q_pe/k_pe layout in the owning LNC2 kernel."""
    assert not query_in_sbuf  # noqa: S101

    tokens = q_latent.shape[0]
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
    assert wq_b.shape[1] == num_heads * qk_head_dim

    q_latent_normed = _rmsnorm(q_latent, q_norm_w, norm_eps)
    q = torch.matmul(q_latent_normed, wq_b).view(tokens, num_heads, qk_head_dim)
    q_nope = q[..., :qk_nope_head_dim]
    q_pe = _hf_halfsplit_rope(
        q[..., qk_nope_head_dim:],
        cos.unsqueeze(1),
        sin.unsqueeze(1),
    )

    k_pe = _hf_halfsplit_rope(
        kv_row[..., :qk_rope_head_dim].unsqueeze(1),
        cos.unsqueeze(1),
        sin.unsqueeze(1),
    ).squeeze(1)
    kv_latent_normed = _rmsnorm(kv_row[..., qk_rope_head_dim:], kv_norm_w, norm_eps)
    q_absorbed = torch.einsum("thd,hdc->thc", q_nope, q_absorb_w)
    q_absorbed = (
        q_absorbed.permute(2, 0, 1)
        .reshape(kv_lora_rank // P_MAX, P_MAX, tokens, num_heads)
        .permute(1, 0, 2, 3)
        .contiguous()
    )
    q_pe_padded = torch.zeros((P_MAX, tokens, num_heads), dtype=q_pe.dtype)
    q_pe_padded[:qk_rope_head_dim] = q_pe.permute(2, 0, 1)

    return {
        "q_absorbed": q_absorbed,
        "q_pe": q_pe_padded,
        "kv_row_new": torch.cat((k_pe, kv_latent_normed), dim=-1),
        "q_latent_normed": q_latent_normed,
    }


_HF_LAYOUT_TORCH_REF = torch_ref_wrapper(_mla_decode_q_kv_up_hf_layout_ref)


def _build_inputs(rank_id: int) -> dict:
    """Create one distinct head shard while keeping complete latents rank-identical."""
    np.random.seed(17)
    dtype = np.dtype(ml_dtypes.bfloat16)
    qk_head_dim = QK_NOPE + QK_ROPE
    cos, sin = rope_tables(_TOKENS, QK_ROPE)

    q_latent = rand((_TOKENS, Q_LORA), dtype)
    kv_row = rand((_TOKENS, KV_ROW), dtype)
    q_norm_w = rand((1, Q_LORA), np.float32, std=0.1) + 1.0
    kv_norm_w = rand((1, KV_LORA), np.float32, std=0.1) + 1.0

    full_wq_b = rand((Q_LORA, _HEADS * qk_head_dim), dtype)
    full_q_absorb_w = rand((_HEADS, QK_NOPE, KV_LORA), dtype)
    head_start = rank_id
    col_start = head_start * qk_head_dim

    return {
        "q_latent": q_latent,
        "kv_row": kv_row,
        "q_norm_w": q_norm_w,
        "kv_norm_w": kv_norm_w,
        "wq_b": full_wq_b[:, col_start : col_start + qk_head_dim],
        "q_absorb_w": full_q_absorb_w[head_start : head_start + 1],
        "cos": cos,
        "sin": sin,
        "num_heads": _HEADS,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "kv_lora_rank": KV_LORA,
    }


def _build_local_inputs(rank_id: int) -> dict:
    """Exercise both q head blocks while isolating LNC2 rank-local compute from the collective."""
    assert rank_id == 0
    inputs = _build_inputs(rank_id)
    dtype = inputs["wq_b"].dtype
    qk_head_dim = QK_NOPE + QK_ROPE
    inputs["wq_b"] = np.concatenate(
        (inputs["wq_b"], rand((Q_LORA, qk_head_dim), dtype)),
        axis=1,
    )
    inputs["q_absorb_w"] = np.concatenate(
        (inputs["q_absorb_w"], rand((1, QK_NOPE, KV_LORA), dtype)),
        axis=0,
    )
    inputs["num_heads"] = _HEADS
    return inputs


@pytest.mark.platforms(exclude=_NON_TRN2)
class TestMlaDecodeQKvUpLnc2:
    """Both programs of an LNC2 launch run the kernel on the same inputs."""

    @pytest.mark.fast
    def test_rank_local_absorb_matches_torch(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            # Published to shared HBM: the kernel keeps q_latent_normed private to each program.
            kernel_entry=q_kv_up_published,
            torch_ref=_HF_LAYOUT_TORCH_REF,
            per_rank_input_generator=_build_local_inputs,
            collective_ranks=1,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=[
                "q_absorbed",
                "q_pe",
                "kv_row_new",
                "q_latent_normed",
            ],
            rtol=3e-2,
            atol=1e-2,
            custom_comparator=_bf16_golden,
        )
