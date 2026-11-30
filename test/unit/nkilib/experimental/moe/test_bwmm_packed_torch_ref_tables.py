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
"""The packed BWMM torch references with block tables match per-expert one-expert runs."""

import nki.language as nl
import pytest
import torch
from nkilib_src.nkilib.core.utils.common_types import ActFnType
from nkilib_src.nkilib.experimental.moe.bwd.bwmm_bwd_packed_torch import blockwise_mm_bwd_packed_torch_ref
from nkilib_src.nkilib.experimental.moe.bwd.moe_bwd_parameters import ClampLimits
from nkilib_src.nkilib.experimental.moe.forward.bwmm_shard_on_I_packed_torch import (
    blockwise_mm_shard_on_I_packed_torch_ref,
)

_B = 128
_H = 64
_I = 32


def _tables(counts, num_blocks):
    """Expert-major tables as Titan builds them: each expert runs ceil(count / B) blocks from its first row."""
    expert, row_start, valid = [], [], []
    start = 0
    for e, count in enumerate(counts):
        for k in range((count + _B - 1) // _B):
            expert.append(e)
            row_start.append(start + k * _B)
            valid.append(min(_B, count - k * _B))
        start += count
    active = len(expert)
    pad = num_blocks - active
    as_table = lambda v: torch.tensor(v + [0] * pad, dtype=torch.int32).reshape(-1, 1)  # noqa: E731
    return as_table(expert), as_table(row_start), as_table(valid), torch.tensor([[active]], dtype=torch.int32)


def _one_expert_counts(count, capacity):
    blocks = capacity // _B
    valid = torch.clamp(count - torch.arange(blocks) * _B, 0, _B).to(torch.int32).reshape(-1, 1)
    return valid, torch.tensor([[(count + _B - 1) // _B]], dtype=torch.int32)


def _inputs(counts, seed=0):
    g = torch.Generator().manual_seed(seed)
    num_experts = len(counts)
    num_blocks = -(-sum(counts) // _B) + num_experts
    capacity = num_blocks * _B
    # bf16-representable values in fp32, as the test framework passes them to the references.
    bf16 = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    x = bf16(torch.rand(capacity, _H, generator=g) - 0.5)
    aff = bf16(torch.rand(capacity, 1, generator=g))
    w_gu = bf16((torch.rand(num_experts, _H, 2, _I, generator=g) - 0.5) * 0.2)
    w_d = bf16((torch.rand(num_experts, _I, _H, generator=g) - 0.5) * 0.2)
    dy = bf16(torch.rand(capacity, _H, generator=g) - 0.5)
    return x, aff, w_gu, w_d, dy, num_blocks, capacity


def _forward(x, aff, w_gu, w_d, valid, active, **tables):
    return blockwise_mm_shard_on_I_packed_torch_ref(
        x, aff, w_gu, w_d, valid, active, _B, activation_function=ActFnType.SiLU, checkpoint_activation=True, **tables
    )


def _backward(x, aff, w_gu, w_d, ckpt, dy, valid, active, **tables):
    return blockwise_mm_bwd_packed_torch_ref(
        x,
        aff,
        w_gu,
        w_d,
        ckpt["gate_up_activations_T"],
        ckpt["down_activations"],
        dy,
        valid,
        active,
        _B,
        activation_type=ActFnType.SiLU,
        compute_dtype=nl.bfloat16,
        accumulation_dtype=nl.float32,
        **tables,
    )


@pytest.mark.parametrize("counts", [(130, 0, 77), (128, 129), (1, 255, 3, 128)])
def test_tables_match_per_expert_runs(counts):
    x, aff, w_gu, w_d, dy, num_blocks, capacity = _inputs(counts)
    expert, row_start, valid, active = _tables(counts, num_blocks)
    tables = {"packed_block_expert": expert, "packed_block_row_start": row_start}
    fwd = _forward(x, aff, w_gu, w_d, valid, active, **tables)
    bwd = _backward(x, aff, w_gu, w_d, fwd, dy, valid, active, **tables)

    start = 0
    for e, count in enumerate(counts):
        rows = slice(start, start + count)
        if count:
            # One expert alone on its own rows, without tables.
            local_capacity = -(-count // _B) * _B
            pad = local_capacity - count
            zeros_h = torch.zeros(pad, _H, dtype=x.dtype)
            x_e = torch.cat([x[rows], zeros_h])
            aff_e = torch.cat([aff[rows], torch.zeros(pad, 1, dtype=aff.dtype)])
            dy_e = torch.cat([dy[rows], zeros_h])
            valid_e, active_e = _one_expert_counts(count, local_capacity)
            w_e = (w_gu[e : e + 1], w_d[e : e + 1])
            fwd_e = _forward(x_e, aff_e, *w_e, valid_e, active_e)
            bwd_e = _backward(x_e, aff_e, *w_e, fwd_e, dy_e, valid_e, active_e)
            torch.testing.assert_close(fwd["output"][rows], fwd_e["output"][:count])
            torch.testing.assert_close(bwd["hidden_states_grad"][rows], bwd_e["hidden_states_grad"][:count])
            torch.testing.assert_close(
                bwd["expert_affinities_masked_grad"][rows], bwd_e["expert_affinities_masked_grad"][:count]
            )
            torch.testing.assert_close(bwd["gate_up_proj_weight_grad"][e], bwd_e["gate_up_proj_weight_grad"][0])
            torch.testing.assert_close(bwd["down_proj_weight_grad"][e], bwd_e["down_proj_weight_grad"][0])
        else:
            assert not bwd["gate_up_proj_weight_grad"][e].any()  # noqa: S101
            assert not bwd["down_proj_weight_grad"][e].any()  # noqa: S101
        start += count
    # Rows past the received rows, up to the last block's end, are zero.
    assert not fwd["output"][start:].any()  # noqa: S101
    assert not bwd["hidden_states_grad"][start:].any()  # noqa: S101


def test_bias_clamp_swish_matches_autograd():
    """GPT-OSS experts: the references match autograd of swish(clamp(gate)) * clamp(up) with biases."""
    counts, gate_hi, up_lo, up_hi = (130, 0, 77), 7.0, -6.0, 8.0
    x, aff, w_gu, w_d, dy, num_blocks, _ = _inputs(counts)
    expert, row_start, valid, active = _tables(counts, num_blocks)
    g = torch.Generator().manual_seed(1)
    # About one in ten gate and up values lies past each limit.
    b_gu = (torch.rand(len(counts), 2, _I, generator=g) * 18 - torch.tensor([9.0, 8.0]).view(1, 2, 1)).bfloat16()
    b_d = (torch.rand(len(counts), _H, generator=g) - 0.5).bfloat16()
    tables = {"packed_block_expert": expert, "packed_block_row_start": row_start}
    fwd = blockwise_mm_shard_on_I_packed_torch_ref(
        x, aff, w_gu, w_d, valid, active, _B, activation_function=ActFnType.Swish, checkpoint_activation=True,
        gate_and_up_proj_bias=b_gu, down_proj_bias=b_d, gate_clamp_upper_limit=gate_hi,
        up_clamp_lower_limit=up_lo, up_clamp_upper_limit=up_hi, **tables,
    )  # fmt: skip
    bwd = blockwise_mm_bwd_packed_torch_ref(
        x, aff, w_gu, w_d, fwd["gate_up_activations_T"], fwd["down_activations"], dy, valid, active, _B,
        activation_type=ActFnType.Swish, compute_dtype=nl.bfloat16, accumulation_dtype=nl.float32,
        clamp_limits=ClampLimits(
            non_linear_clamp_upper_limit=gate_hi, linear_clamp_lower_limit=up_lo, linear_clamp_upper_limit=up_hi
        ),
        bias_grad=True, **tables,
    )  # fmt: skip
    leaves = [t.float().clone().requires_grad_(True) for t in (x, aff, w_gu, w_d, b_gu, b_d)]
    x_, aff_, w_gu_, w_d_, b_gu_, b_d_ = leaves
    out, start = torch.zeros_like(x), 0
    for e, count in enumerate(counts):
        rows = slice(start, start + count)
        gate = torch.clamp(x_[rows] @ w_gu_[e, :, 0] + b_gu_[e, 0], max=gate_hi)
        up = torch.clamp(x_[rows] @ w_gu_[e, :, 1] + b_gu_[e, 1], min=up_lo, max=up_hi)
        out[rows] = ((gate * torch.sigmoid(1.702 * gate) * up) @ w_d_[e] + b_d_[e]) * aff_[rows]
        start += count
    (out * dy).sum().backward()

    def close(actual, expected):
        scale = expected.abs().max().item()
        torch.testing.assert_close(actual.float(), expected.detach(), rtol=2e-2, atol=2e-2 * scale)

    close(fwd["output"][:start], out[:start])
    assert x_.grad is not None and aff_.grad is not None
    close(bwd["hidden_states_grad"][:start], x_.grad[:start])
    close(bwd["expert_affinities_masked_grad"][:start], aff_.grad[:start])
    for name, leaf in (
        ("gate_up_proj_weight_grad", w_gu_),
        ("down_proj_weight_grad", w_d_),
        ("gate_and_up_proj_bias_grad", b_gu_),
        ("down_proj_bias_grad", b_d_),
    ):
        close(bwd[name], leaf.grad)
    assert not bwd["gate_and_up_proj_bias_grad"][1].any() and not bwd["down_proj_bias_grad"][1].any()  # noqa: S101
