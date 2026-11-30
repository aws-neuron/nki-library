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

"""Multi-LoRA inputs shared by the QKV, output projection and MLP kernels.

Public kernels take LoRA tensors as flat optional arguments and group them once into a LoRAParameters
(per-token adapter_ids plus one LoRAWeights per projection), which their internals pass around.
"""

from dataclasses import dataclass, field

import nki.language as nl

from .lora_validation import _validate_adapter_ids, _validate_lora_weights


@dataclass
class LoRAWeights(nl.NKIObject):
    """One projection's LoRA slot tensors: A [num_slots, in, rank] projects the input down to the rank,
    B [num_slots, rank, out] projects it back up."""

    A: nl.NkiTensor
    B: nl.NkiTensor | None = None

    @property
    def num_slots(self) -> int:
        return self.A.shape[0]

    @property
    def rank(self) -> int:
        return self.A.shape[2]

    def validate(
        self,
        name: str,
        in_features: int,
        out_features: int | None = None,
        num_slots: int | None = None,
        rank: int | None = None,
        min_in_rows: bool = False,
    ) -> tuple[int, int]:
        """Check the shapes (see ``_validate_lora_weights``); returns (num_slots, rank)."""
        return _validate_lora_weights(
            name=name,
            lora_A=self.A,
            lora_B=self.B,
            in_features=in_features,
            out_features=out_features,
            num_slots=num_slots,
            rank=rank,
            min_in_rows=min_in_rows,
        )


@dataclass
class LoRAParameters(nl.NKIObject):
    """A kernel's LoRA inputs: per-token adapter_ids and the LoRA weights of each named projection.

    ``shared_adapter`` is the caller's promise that every token uses ``adapter_ids[0]`` (for example
    a prefill of one request). Kernels may then load only that adapter; otherwise they route each
    token to its own adapter.
    """

    adapter_ids: nl.NkiTensor | None = None
    projections: dict = field(default_factory=dict)
    shared_adapter: bool = False

    @staticmethod
    def build(
        adapter_ids: nl.NkiTensor | None, **pairs: tuple[nl.NkiTensor | None, nl.NkiTensor | None]
    ) -> "LoRAParameters":
        """Group ``name=(A, B)`` pairs; a pair of two Nones means the projection has no LoRA (a
        half-given pair is kept so validation can reject it)."""
        return LoRAParameters(
            adapter_ids,
            {name: LoRAWeights(A, B) if A != None or B != None else None for name, (A, B) in pairs.items()},
        )

    def with_adapter_ids(self, adapter_ids: nl.NkiTensor | None) -> "LoRAParameters":
        """The same weights with other adapter ids (e.g. one token tile's)."""
        return LoRAParameters(adapter_ids, self.projections, self.shared_adapter)

    def weights(self, name: str) -> LoRAWeights | None:
        """The named projection's weights, or None when it has no LoRA."""
        return self.projections.get(name)

    def has(self, name: str) -> bool:
        lora_weights = self.projections.get(name)
        return lora_weights != None and lora_weights.A != None

    @property
    def enabled(self) -> bool:
        return any(self.has(name) for name in self.projections)

    def validate_adapter_ids(self, num_tokens: int) -> None:
        _validate_adapter_ids(self.adapter_ids, num_tokens)


@dataclass
class LoRAProjection(nl.NKIObject):
    """One projection for ``_lora_per_token_delta``: its LoRA weights and where its delta goes.

    ``out`` [T, out_dim] receives the delta (an SBUF tile directly, an HBM tensor with one DMA).
    ``b_col_start`` is the first column of B this projection reads; it reads B[:, :, b_col_start :
    b_col_start + out_dim]. It is nonzero when the projection owns a slice of a wider B: in a fused
    QKV B, k starts at q_out and v at q_out + kv_out; under LNC=2, O-proj and MLP down read only
    this program's H shard.
    """

    weights: LoRAWeights
    out: nl.NkiTensor
    out_dim: int
    b_col_start: int = 0
