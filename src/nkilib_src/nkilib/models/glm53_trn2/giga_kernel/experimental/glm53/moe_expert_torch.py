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

"""NumPy reference for :mod:`moe_expert`: whole experts on block-FP8 weights.

The weights are E4M3 payloads with 128 x 128 block scales. ``payload * block scale`` rounded to bf16 is
the checkpoint's bf16 weight, which is what the kernel dequantizes on chip; a value the checkpoint
stores as a halved payload with a doubled scale dequantizes to the same weight, so the stored form
needs no special case here. The kernel's precision points are mirrored: each LNC2 program's gate/up
partial over its hidden half is rounded to bf16 before the two are added, the SiLU product is rounded
to bf16, and the down projections accumulate in fp32.
"""

import ml_dtypes
import nki.language as nl
import numpy as np

BLOCK = 128
"""Rows and columns one block scale covers."""
_BF16 = ml_dtypes.bfloat16


def _bf16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, np.float32).astype(_BF16).astype(np.float32)


def _e4m3(payload: np.ndarray) -> np.ndarray:
    """The payload as fp32 values; raw uint8 bytes are the Trn2 (non-OCP) E4M3 encoding."""
    array = np.asarray(payload)
    if array.dtype == np.uint8:
        array = array.view(nl.float8_e4m3)
    return array.astype(np.float32)


def dequantize_block_fp8_gate_up(payload: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """``[E, H, 2, I]`` E4M3 times its ``[E, 2, I/128, H/128]`` block scales, rounded to bf16."""
    s = np.repeat(np.repeat(np.asarray(scale, np.float32), BLOCK, axis=2), BLOCK, axis=3)  # [E, 2, I, H]
    return _bf16(_e4m3(payload) * s.transpose(0, 3, 1, 2))


def dequantize_block_fp8_down(payload: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """``[E, I, H]`` E4M3 times its ``[E, H/128, I/128]`` block scales, rounded to bf16."""
    s = np.repeat(np.repeat(np.asarray(scale, np.float32), BLOCK, axis=1), BLOCK, axis=2)  # [E, H, I]
    return _bf16(_e4m3(payload) * s.transpose(0, 2, 1))


def block_fp8_experts_ref(
    rows: np.ndarray,
    gate_up: np.ndarray,
    gate_up_scale: np.ndarray,
    down: np.ndarray,
    down_scale: np.ndarray,
    affinities: np.ndarray | None = None,
    full_precision: bool = False,
) -> np.ndarray:
    """Sum of SiLU experts over ``rows``, as :func:`moe_expert.expert_lnc2` computes it.

    Args:
        rows (np.ndarray): [M, H] activations.
        gate_up, gate_up_scale, down, down_scale: ``E`` experts' block-FP8 weights (see the dequantizers).
        affinities (np.ndarray): [M, E] routed weights, 0 for rows not routed to an expert; None sums the
            experts unweighted, as the shared expert's sub-experts are.
        full_precision (bool): Keep every intermediate in fp32 instead of the kernel's bf16 roundings.

    Returns:
        np.ndarray: [M, H] fp32.
    """
    x = np.asarray(rows, np.float32)
    rnd = (lambda v: np.asarray(v, np.float32)) if full_precision else _bf16
    lane = x.shape[1] // 2
    w_gu = dequantize_block_fp8_gate_up(gate_up, gate_up_scale)
    w_down = dequantize_block_fp8_down(down, down_scale)
    out = np.zeros_like(x)
    for e in range(w_gu.shape[0]):
        gu = sum(
            rnd(x[:, h * lane : (h + 1) * lane] @ w_gu[e, h * lane : (h + 1) * lane].reshape(lane, -1))
            for h in range(2)
        ).reshape(x.shape[0], 2, -1)
        gate, up = gu[:, 0], gu[:, 1]
        y = rnd(gate / (1.0 + np.exp(-gate)) * up) @ w_down[e]
        out += y if affinities is None else np.asarray(affinities, np.float32)[:, e : e + 1] * y
    return out
