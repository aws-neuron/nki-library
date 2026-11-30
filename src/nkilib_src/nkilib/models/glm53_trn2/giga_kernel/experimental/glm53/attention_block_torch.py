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

"""Torch reference for the Trn2 LNC2 attention layer, at the kernel's signature."""

import inspect

from . import attention_block_torch_base as _base
from .attention_block import glm53_dsa_attention_decode_layer_trn2_kernel


def glm53_dsa_attention_decode_layer_trn2_torch_ref(**kwargs):
    """Evaluate the Trn2 attention layer: ``attention_block_torch_base``'s reference at the kernel's ABI."""
    full_precision = kwargs.pop("full_precision", False)
    # The additive key-residency mask is a device-side hoist of a threshold the reference derives
    # from idx_positions directly, so it carries no information the reference does not already have.
    # It is accepted (the signature below mirrors the kernel's ABI exactly) and dropped.
    kwargs.pop("idx_mask_add", None)
    return _base.glm53_dsa_attention_decode_layer_torch_ref(**kwargs, full_precision=full_precision)


glm53_dsa_attention_decode_layer_trn2_torch_ref.__signature__ = inspect.signature(
    glm53_dsa_attention_decode_layer_trn2_kernel
)
