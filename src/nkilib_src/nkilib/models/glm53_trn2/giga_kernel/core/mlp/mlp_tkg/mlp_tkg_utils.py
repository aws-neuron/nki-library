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

"""Input load and RMS normalization for the bf16 decode MLP."""

import nki.language as nl

from ...utils.allocator import SbufManager
from ..mlp_parameters import MLPParameters
from .mlp_tkg_constants import MLPTKGConstantsDimensionSizes
from .mlp_tkg_rmsnorm import rmsnorm_tkg


def input_norm_load(
    input: nl.NkiTensor,
    params: MLPParameters,
    dims: MLPTKGConstantsDimensionSizes,
    sbm: SbufManager,
) -> nl.NkiTensor:
    """
    Load input activations from HBM and apply RMS normalization.

    Allocates the output SBUF buffer on the heap and returns it in the [H0, T, H1_shard] layout.

    Args:
        input (NkiTensor): Input hidden state [B, S, H] in HBM.
        params (MLPParameters): Normalization parameters and settings.
        dims (MLPTKGConstantsDimensionSizes): Dimension data.
        sbm (SbufManager): SBUF allocation manager.

    Returns:
        NkiTensor: SBUF [H0, T, H1_shard].
    """
    output = sbm.alloc_heap(
        (dims.H0, dims.H1_shard * dims.T),
        dtype=params.output_dtype,
        buffer=nl.sbuf,
        name="input_sbuf",
    )

    return rmsnorm_tkg(
        input=input,
        gamma=params.normalization_weights_tensor,
        output=output,
        hidden_scale=1.0 / dims.H,
        eps=params.eps,
        sbm=sbm,
    )
