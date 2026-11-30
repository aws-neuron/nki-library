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

"""Parameters and argument validation for the bf16 decode MLP."""

from dataclasses import dataclass

import nki.language as nl

from ..utils.kernel_assert import kernel_assert

TKG_MAX_TOKENS = 16
"""Most tokens one call takes: one BxS tile, which the column-tiled projections fit in one 32-column PE tile."""


@dataclass
class MLPParameters(nl.NKIObject):
    hidden_tensor: nl.NkiTensor
    gate_proj_weights_tensor: nl.NkiTensor
    up_proj_weights_tensor: nl.NkiTensor
    down_proj_weights_tensor: nl.NkiTensor
    normalization_weights_tensor: nl.NkiTensor
    output_dtype: object
    eps: float
    batch_size: int
    sequence_len: int
    hidden_size: int
    intermediate_size: int

    def __init__(
        self,
        hidden_tensor: nl.NkiTensor,
        gate_proj_weights_tensor: nl.NkiTensor,
        up_proj_weights_tensor: nl.NkiTensor,
        down_proj_weights_tensor: nl.NkiTensor,
        normalization_weights_tensor: nl.NkiTensor,
        output_dtype,
        eps: float,
    ):
        kernel_assert(len(hidden_tensor.shape) == 3, "MLP hidden_tensor must have shape [B, S, H]")
        self.hidden_tensor = hidden_tensor
        self.gate_proj_weights_tensor = gate_proj_weights_tensor
        self.up_proj_weights_tensor = up_proj_weights_tensor
        self.down_proj_weights_tensor = down_proj_weights_tensor
        self.normalization_weights_tensor = normalization_weights_tensor
        self.output_dtype = output_dtype
        self.eps = eps
        self.batch_size = hidden_tensor.shape[0]
        self.sequence_len = hidden_tensor.shape[1]
        self.hidden_size = down_proj_weights_tensor.shape[-1]
        kernel_assert(
            len(up_proj_weights_tensor.shape) == 2,
            f"MLP expects up weight to have two dimensions. Got {len(up_proj_weights_tensor.shape)}",
        )
        self.intermediate_size = up_proj_weights_tensor.shape[1]


def validate_mlp_arguments(params: MLPParameters):
    BxS = params.batch_size * params.sequence_len
    H = params.hidden_size
    I = params.intermediate_size

    kernel_assert(nl.program_ndim() == 1, "mlp expects a one-dimensional LNC2 launch")
    kernel_assert(H % 128 == 0, f"Unsupported hidden dimension {H}; expected H % 128 == 0.")
    kernel_assert(BxS > 0, f'Unsupported batch by sequence dimension {BxS}; expected BxS to be positive.')
    kernel_assert(BxS <= TKG_MAX_TOKENS, f"Unsupported BxS {BxS}; expected BxS <= {TKG_MAX_TOKENS}.")
    kernel_assert(I > 0, f'Unsupported intermediate dimension {I}; expected I to be positive.')
    kernel_assert(
        list(params.up_proj_weights_tensor.shape) == [H, I],
        f"MLP expects up proj weight to have shape [H, I]. Got {list(params.up_proj_weights_tensor.shape)}",
    )
    kernel_assert(
        list(params.down_proj_weights_tensor.shape) == [I, H],
        f"MLP expects down proj weight to have shape [I, H]. Got {list(params.down_proj_weights_tensor.shape)}",
    )
    kernel_assert(
        params.gate_proj_weights_tensor.shape == params.up_proj_weights_tensor.shape,
        f"Gate and up projection weight shapes do not match. "
        f"Got gate shape {params.gate_proj_weights_tensor.shape} "
        f"and up shape {params.up_proj_weights_tensor.shape}",
    )
    for name, tensor in (
        ("hidden_tensor", params.hidden_tensor),
        ("gate_proj_weights_tensor", params.gate_proj_weights_tensor),
        ("up_proj_weights_tensor", params.up_proj_weights_tensor),
        ("down_proj_weights_tensor", params.down_proj_weights_tensor),
        ("normalization_weights_tensor", params.normalization_weights_tensor),
    ):
        kernel_assert(tensor.dtype == nl.bfloat16, f"Unsupported {name} dtype: got {tensor.dtype}, expected bf16.")
