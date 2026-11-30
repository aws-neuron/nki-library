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

"""Negative tests: unsupported or malformed multi-LoRA inputs are rejected instead of silently
producing a wrong or base-only result. These run on the host against the validation functions and
the torch references (which mirror the kernels' rejections)."""

from types import SimpleNamespace
from typing import Any

import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.core.lora.lora_parameters import LoRAParameters, LoRAWeights
from nkilib_src.nkilib.core.lora.lora_validation import _validate_adapter_ids, _validate_lora_weights
from nkilib_src.nkilib.core.mlp.mlp_parameters import _validate_mlp_lora_arguments
from nkilib_src.nkilib.core.output_projection.output_projection_tkg import _validate_lora_o
from nkilib_src.nkilib.core.output_projection.output_projection_tkg_torch import output_projection_tkg_torch_ref
from nkilib_src.nkilib.core.qkv.qkv_cte import _validate_lora as _validate_qkv_cte_lora
from nkilib_src.nkilib.core.qkv.qkv_tkg import _validate_lora
from nkilib_src.nkilib.core.qkv.qkv_tkg_torch import qkv_tkg_torch_ref
from nkilib_src.nkilib.core.utils.common_types import NormType, QuantizationType

SLOTS, H, RANK, I = 4, 256, 16, 384


def t(*shape) -> Any:
    """Shape-only stand-in for a device tensor."""
    return SimpleNamespace(shape=shape)


def ns(**fields) -> Any:
    """Attribute-only stand-in for a config or tensor object."""
    return SimpleNamespace(**fields)


# ---------------------------------------------------------------- shared validators


def test_lora_weights_accepts_matching_shapes():
    assert _validate_lora_weights("q", t(SLOTS, H, RANK), t(SLOTS, RANK, I), H, I) == (SLOTS, RANK)  # noqa: S101


@pytest.mark.parametrize(
    "lora_A, lora_B",
    [
        (t(SLOTS, H + 1, RANK), t(SLOTS, RANK, I)),  # A rows != in_features
        (t(SLOTS, H, RANK), t(SLOTS, RANK + 1, I)),  # B rank != A rank
        (t(SLOTS, H, RANK), t(SLOTS + 1, RANK, I)),  # B slots != A slots
        (t(SLOTS, H, RANK), t(SLOTS, RANK, I + 1)),  # B columns != out_features
        pytest.param(t(H, RANK), t(SLOTS, RANK, I), marks=pytest.mark.fast),  # A not [num_slots, in, rank]
    ],
)
def test_lora_weights_rejects_mismatched_shapes(lora_A, lora_B):
    with pytest.raises(AssertionError):
        _validate_lora_weights("q", lora_A, lora_B, H, I)


def test_lora_weights_padded_rows_only_when_allowed():
    _validate_lora_weights("o", t(SLOTS, H + 64, RANK), t(SLOTS, RANK, I), H, I, min_in_rows=True)
    with pytest.raises(AssertionError):
        _validate_lora_weights("o", t(SLOTS, H + 64, RANK), t(SLOTS, RANK, I), H, I)


@pytest.mark.fast
def test_lora_weights_must_match_other_projection():
    with pytest.raises(AssertionError):
        _validate_lora_weights("k", t(SLOTS, H, RANK * 2), None, H, num_slots=SLOTS, rank=RANK)
    with pytest.raises(AssertionError):
        _validate_lora_weights("k", t(SLOTS + 1, H, RANK), None, H, num_slots=SLOTS, rank=RANK)


@pytest.mark.parametrize("adapter_ids", [None, t(8), t(8, 2), t(4, 1)])
def test_adapter_ids_must_be_one_per_token(adapter_ids):
    with pytest.raises(AssertionError):
        _validate_adapter_ids(adapter_ids, 8)


# ---------------------------------------------------------------- MLP


def _mlp_params(quant=QuantizationType.NONE, tokens=8, **lora):
    pairs = {p: (lora.get(f"lora_{p}_A"), lora.get(f"lora_{p}_B")) for p in ("gate", "up", "down")}
    return ns(
        lora_params=LoRAParameters.build(lora.get("adapter_ids"), **pairs),
        quant_params=ns(quantization_type=quant),
        batch_size=1,
        sequence_len=tokens,
        hidden_size=H,
    )


def _full_mlp_lora(tokens=8):
    return {
        "lora_gate_A": t(SLOTS, H, RANK),
        "lora_gate_B": t(SLOTS, RANK, I),
        "lora_up_A": t(SLOTS, H, RANK),
        "lora_up_B": t(SLOTS, RANK, I),
        "lora_down_A": t(SLOTS, I, RANK),
        "lora_down_B": t(SLOTS, RANK, H),
        "adapter_ids": t(tokens, 1),
    }


@pytest.mark.fast
def test_mlp_lora_valid_and_absent():
    _validate_mlp_lora_arguments(_mlp_params(**_full_mlp_lora()))
    _validate_mlp_lora_arguments(_mlp_params())


@pytest.mark.parametrize(
    "quant", [QuantizationType.STATIC, QuantizationType.ROW, pytest.param(QuantizationType.MX, marks=pytest.mark.fast)]
)
def test_mlp_lora_rejects_quantization(quant):
    with pytest.raises(NotImplementedError):
        _validate_mlp_lora_arguments(_mlp_params(quant=quant, **_full_mlp_lora()))


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"lora_up_B": None}, marks=pytest.mark.fast),  # incomplete gate/up pair
        {"lora_gate_A": None},  # gate B without its A
        pytest.param({"lora_down_B": None}, marks=pytest.mark.fast),  # incomplete down pair
        pytest.param({"adapter_ids": None}, marks=pytest.mark.fast),  # no adapter ids
        {"adapter_ids": t(4, 1)},  # adapter ids not one per token
        {"lora_down_A": t(SLOTS, I + 128, RANK)},  # down input rows != gate/up output columns
        pytest.param({"lora_up_A": t(SLOTS, H, RANK * 2)}, marks=pytest.mark.fast),  # gate and up ranks differ
    ],
)
def test_mlp_lora_rejects_malformed(override):
    with pytest.raises(AssertionError):
        _validate_mlp_lora_arguments(_mlp_params(**{**_full_mlp_lora(), **override}))


# ---------------------------------------------------------------- QKV TKG


def _qkv_cfg(bxs=8, q_heads=2, kv_heads=1, d_head=64):
    return ns(BxS=bxs, H=H, I=(q_heads + 2 * kv_heads) * d_head, d_head=d_head, n_q_heads=q_heads, n_kv_heads=kv_heads)


def _qkv_validate(
    cfg=None, norm_type=NormType.RMS_NORM, transposed_in=False, fused_add=False, buffer=nl.shared_hbm, **override
):
    cfg = cfg or _qkv_cfg()
    args = {
        "lora_q_A": t(SLOTS, H, RANK),
        "lora_k_A": t(SLOTS, H, RANK),
        "lora_v_A": t(SLOTS, H, RANK),
        "lora_qkv_B": t(SLOTS, RANK, cfg.I),
        "adapter_ids": t(cfg.BxS, 1),
    }
    args.update(override)
    q_A, B = args["lora_q_A"], args["lora_qkv_B"]
    lora = LoRAParameters(
        args["adapter_ids"],
        {
            "q": LoRAWeights(q_A, B),
            "k": LoRAWeights(args["lora_k_A"] or q_A, B),
            "v": LoRAWeights(args["lora_v_A"] or q_A, B),
        },
    )
    _validate_lora(ns(buffer=buffer), lora, norm_type, transposed_in, fused_add, cfg)


@pytest.mark.fast
def test_qkv_tkg_lora_valid():
    _qkv_validate()
    _qkv_validate(norm_type=NormType.NO_NORM, lora_k_A=None, lora_v_A=None)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"norm_type": NormType.LAYER_NORM}, marks=pytest.mark.fast),  # only NO_NORM / RMS_NORM
        pytest.param({"transposed_in": True}, marks=pytest.mark.fast),  # needs [B, S, H] HBM input
        {"buffer": nl.sbuf},  # needs HBM input
        pytest.param(
            {"fused_add": True, "norm_type": NormType.NO_NORM}, marks=pytest.mark.fast
        ),  # LNC shards of the fused sum
        pytest.param({"cfg": _qkv_cfg(bxs=129)}, marks=pytest.mark.fast),  # at most 128 tokens per call
        pytest.param({"lora_qkv_B": None}, marks=pytest.mark.fast),
        {"adapter_ids": None},
        pytest.param({"lora_k_A": t(SLOTS, H, RANK * 2)}, marks=pytest.mark.fast),  # k rank != q rank
    ],
)
def test_qkv_tkg_lora_rejects(kwargs):
    with pytest.raises(AssertionError):
        _qkv_validate(**kwargs)


@pytest.mark.fast
def test_qkv_tkg_lora_rejects_head_mismatch():
    cfg = _qkv_cfg()
    cfg.I += 64  # (q + 2 kv) * d_head != I
    with pytest.raises(AssertionError):
        _qkv_validate(cfg=cfg)


def test_qkv_tkg_torch_ref_rejects_mx_lora():
    hidden = torch.zeros(1, 4, H)
    with pytest.raises(ValueError):
        qkv_tkg_torch_ref(
            hidden=hidden,
            qkv_w=torch.zeros(H, 256),
            quantization_type=QuantizationType.MX,
            lora_q_A=torch.zeros(SLOTS, H, RANK),
            lora_qkv_B=torch.zeros(SLOTS, RANK, 256),
            adapter_ids=torch.zeros(4, 1, dtype=torch.int32),
        )


# ---------------------------------------------------------------- output projection TKG


@pytest.mark.fast
def test_output_proj_lora_validation():
    D, B, N, S = 64, 4, 2, 1
    attention = t(D, B, N, S)
    cfg = ns(h_size=H)

    def validate(A, lora_B, ids):
        _validate_lora_o(attention, LoRAParameters(ids, {"o": LoRAWeights(A, lora_B)}), cfg)

    validate(t(SLOTS, N * D, RANK), t(SLOTS, RANK, H), t(B * S, 1))
    validate(t(SLOTS, N * D + 64, RANK), t(SLOTS, RANK, H), t(B * S, 1))  # padded A
    for bad in (
        (t(SLOTS, N * D - 1, RANK), t(SLOTS, RANK, H), t(B * S, 1)),  # A rows < N * D
        (t(SLOTS, N * D, RANK), t(SLOTS, RANK, H - 1), t(B * S, 1)),  # B columns != H
        (t(SLOTS, N * D, RANK), t(SLOTS, RANK, H), t(B * S + 1, 1)),  # adapter ids != B * S
        (t(SLOTS, N * D, RANK), None, t(B * S, 1)),  # B missing
    ):
        with pytest.raises(AssertionError):
            validate(*bad)


@pytest.mark.parametrize(
    "quant, transpose_out", [(QuantizationType.MX, False), (QuantizationType.NONE, True)], ids=["mx", "transpose_out"]
)
def test_output_proj_torch_ref_rejects_unsupported_lora(quant, transpose_out):
    D, B, N, S = 64, 4, 2, 1
    with pytest.raises(ValueError):
        output_projection_tkg_torch_ref(
            attention=torch.zeros(D, B, N, S),
            weight=torch.zeros(N * D, H),
            quantization_type=quant,
            TRANSPOSE_OUT=transpose_out,
            lora_o_A=torch.zeros(SLOTS, N * D, RANK),
            lora_o_B=torch.zeros(SLOTS, RANK, H),
            adapter_ids=torch.from_numpy(np.zeros((B * S, 1), dtype=np.int32)),
        )


# ---------------------------------------------------------------- QKV CTE


def _qkv_cte_validate(
    quant=QuantizationType.NONE,
    norm=NormType.NO_NORM,
    fused_add=False,
    qk_norm=None,
    input_dtype=nl.bfloat16,
    **override,
):
    args = {"lora_qkv_B": t(SLOTS, RANK, I), "lora_k_A": t(SLOTS, H, RANK), "adapter_ids": t(8, 1)}
    args.update(override)
    q_A = t(SLOTS, H, RANK)
    lora = LoRAParameters(
        args["adapter_ids"],
        {
            "q": LoRAWeights(q_A, args["lora_qkv_B"]),
            "k": LoRAWeights(args["lora_k_A"], args["lora_qkv_B"]),
            "v": LoRAWeights(q_A, args["lora_qkv_B"]),
        },
    )
    cfg = ns(fused_norm_type=norm, fused_residual_add=fused_add, qk_norm_pre_rope=qk_norm, qk_norm_post_rope=None)
    _validate_qkv_cte_lora(ns(shape=(1, 8, H), dtype=input_dtype), lora, quant, cfg, ns(I=I))


def test_qkv_cte_lora_valid():
    _qkv_cte_validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(
            {"norm": NormType.RMS_NORM}, marks=pytest.mark.fast
        ),  # LoRA reads the input itself: no in-kernel norm
        pytest.param({"fused_add": True}, marks=pytest.mark.fast),  # nor a fused residual add
        pytest.param(
            {"qk_norm": ns(q_norm=None, k_norm=None)}, marks=pytest.mark.fast
        ),  # nor qk_norm (applied to the base before the delta)
        pytest.param({"lora_qkv_B": None}, marks=pytest.mark.fast),
        pytest.param({"lora_qkv_B": t(SLOTS, RANK, I + 1)}, marks=pytest.mark.fast),  # B columns != fused qkv dim
        pytest.param({"lora_k_A": t(SLOTS, H, RANK * 2)}, marks=pytest.mark.fast),  # k rank != q rank
        pytest.param({"adapter_ids": None}, marks=pytest.mark.fast),
        {"adapter_ids": t(8)},
    ],
)
def test_qkv_cte_lora_rejects(kwargs):
    with pytest.raises(AssertionError):
        _qkv_cte_validate(**kwargs)


@pytest.mark.fast
def test_qkv_cte_lora_rejects_mx():
    with pytest.raises(AssertionError):
        _qkv_cte_validate(quant=QuantizationType.MX)


@pytest.mark.fast
def test_qkv_cte_lora_rejects_fp8_input():
    # The delta reuses the base projection's transposed input, which holds fp8 values for an fp8 input.
    with pytest.raises(AssertionError):
        _qkv_cte_validate(input_dtype=nl.float8_e4m3)
