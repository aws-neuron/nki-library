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

"""Shape validation for multi-LoRA slot tensors, shared by the QKV, output projection and MLP kernels."""

import nki.language as nl

from ..utils.kernel_assert import kernel_assert


def _validate_lora_weights(
    name: str,
    lora_A: nl.NkiTensor | None,
    lora_B: nl.NkiTensor | None,
    in_features: int,
    out_features: int | None = None,
    num_slots: int | None = None,
    rank: int | None = None,
    min_in_rows: bool = False,
) -> tuple[int, int]:
    """Check one projection's LoRA slot tensors and return their (num_slots, rank).

    Args:
        name: Projection name used in error messages (e.g. "gate", "o").
        lora_A: [num_slots, in_features, rank] A slots.
        lora_B: [num_slots, rank, out_features] B slots, or None to check A only.
        in_features: Expected A rows (a lower bound when ``min_in_rows``, for padded A).
        out_features: Expected B columns; not checked when None.
        num_slots: Expected slot count, when it must match another projection.
        rank: Expected rank, when it must match another projection.
        min_in_rows: Allow A to have more rows than ``in_features`` (padding rows are ignored).

    Returns:
        (num_slots, rank) of these tensors.
    """
    kernel_assert(lora_A != None, f"lora_{name}_A is required")
    kernel_assert(len(lora_A.shape) == 3, f"lora_{name}_A must be [num_slots, in, rank], got {lora_A.shape}")
    a_slots, a_rows, a_rank = lora_A.shape
    rows_ok = a_rows >= in_features if min_in_rows else a_rows == in_features
    kernel_assert(rows_ok, f"lora_{name}_A must have {in_features} input rows, got {lora_A.shape}")
    if num_slots != None:
        kernel_assert(a_slots == num_slots, f"lora_{name}_A must have {num_slots} slots, got {lora_A.shape}")
    if rank != None:
        kernel_assert(a_rank == rank, f"lora_{name}_A must have rank {rank}, got {lora_A.shape}")
    if lora_B != None:
        expected = (a_slots, a_rank, out_features if out_features != None else lora_B.shape[2])
        kernel_assert(tuple(lora_B.shape) == expected, f"lora_{name}_B must be {list(expected)}, got {lora_B.shape}")
    return a_slots, a_rank


def _validate_adapter_ids(adapter_ids: nl.NkiTensor | None, num_tokens: int) -> None:
    """Check adapter_ids is [num_tokens, 1] (one int32 slot id per token)."""
    kernel_assert(adapter_ids != None, "LoRA requires adapter_ids")
    kernel_assert(
        tuple(adapter_ids.shape) == (num_tokens, 1),
        f"adapter_ids must be [tokens={num_tokens}, 1], got {adapter_ids.shape}",
    )
