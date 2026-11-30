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

"""EAGLE3 draft decode kernel for GPT-OSS-120B (experimental).

The whole draft step in one kernel: the ``fc`` fold of the target's aux hidden states, then
one Llama decoder layer with a dense MLP per draft pass (fused embedding and input norms,
TP attention with a paged KV cache, all-reduce, residual, RMSNorm, dense SwiGLU MLP,
all-reduce, residual, fused sampling tail).
"""

from .draft_decode_layer import eagle3_draft_decode_kernel

__all__ = ["eagle3_draft_decode_kernel"]
