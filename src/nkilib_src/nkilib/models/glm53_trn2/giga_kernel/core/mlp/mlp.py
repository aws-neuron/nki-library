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

"""The bf16 token-generation MLP the GLM5.3 dense layers run: RMS norm, SiLU-gated projections, SBUF output."""

import nki.language as nl

from ..utils.allocator import SbufManager
from ..utils.kernel_assert import kernel_assert
from .mlp_parameters import MLPParameters, validate_mlp_arguments
from .mlp_tkg.mlp_tkg import MLP_SBUF_BYTES, mlp_tkg


def mlp(
    hidden_tensor: nl.NkiTensor,
    gate_proj_weights_tensor: nl.NkiTensor,
    up_proj_weights_tensor: nl.NkiTensor,
    down_proj_weights_tensor: nl.NkiTensor,
    normalization_weights_tensor: nl.NkiTensor,
    output_dtype,
    eps: float,
) -> list[nl.NkiTensor]:
    """
    Run one bf16 decode MLP and return its output in SBUF. A sub-kernel: call it from inside a kernel.

    Computation:
        normed = RMSNorm(hidden_tensor) * normalization_weights_tensor
        out = (SiLU(normed @ gate) * (normed @ up)) @ down

    Gate/up and down projections are column-tiled.

    Dimensions:
        B: Batch size. S: Sequence length, with B x S <= 16. H: Hidden size. I: Intermediate size.

    Args:
        hidden_tensor (nl.NkiTensor): [B, S, H] bf16 input in HBM (private or shared).
        gate_proj_weights_tensor (nl.NkiTensor): [H, I] gate projection weights.
        up_proj_weights_tensor (nl.NkiTensor): [H, I] up projection weights.
        down_proj_weights_tensor (nl.NkiTensor): [I, H] down projection weights.
        normalization_weights_tensor (nl.NkiTensor): [1, H] RMS norm weights.
        output_dtype: Output dtype.
        eps (float): RMS norm epsilon.

    Returns:
        list: ``[out]`` with ``out`` the ``[B x S, H]`` SBUF output (this program's H shard at LNC2).
    """
    kernel_assert(hidden_tensor.buffer != nl.sbuf, "mlp: hidden_tensor must be in HBM")
    mlp_params = MLPParameters(
        hidden_tensor=hidden_tensor,
        gate_proj_weights_tensor=gate_proj_weights_tensor,
        up_proj_weights_tensor=up_proj_weights_tensor,
        down_proj_weights_tensor=down_proj_weights_tensor,
        normalization_weights_tensor=normalization_weights_tensor,
        output_dtype=output_dtype,
        eps=eps,
    )
    validate_mlp_arguments(mlp_params)

    sbm = SbufManager(0, MLP_SBUF_BYTES)
    sbm.set_name_prefix("mlp_")
    return mlp_tkg(mlp_params, sbm=sbm)
