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

"""Helpers shared by the GLM5.3 gigakernel tests."""

import nki.isa as nisa
import nki.language as nl


def publish_shared(tensor: nl.NkiTensor) -> nl.NkiTensor:
    """Return ``tensor`` copied to shared HBM.

    A top-level test kernel's outputs must be in shared HBM, but the gigakernel's sub-kernels publish
    some outputs to private HBM, where the collectives that consume them inside the gigakernel read them.
    """
    out = nl.ndarray(tensor.shape, dtype=tensor.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=tensor)
    return out
