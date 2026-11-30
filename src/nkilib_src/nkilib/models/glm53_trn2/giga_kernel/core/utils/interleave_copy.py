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

"""Interleaved PSUM to SBUF copy that alternates between the Scalar and Vector engines.

Callers pass a monotonically increasing ``index`` per copy. Even indices copy on the Scalar
(activation) engine, odd indices on the Vector engine, so consecutive drains run in parallel.
"""

import nki.isa as nisa
import nki.language as nl

from .kernel_assert import kernel_assert


def interleave_copy(dst: nl.NkiTensor, src: nl.NkiTensor, index: int = 0):
    """Copy ``src`` into ``dst`` on the Scalar engine for an even ``index`` and the Vector engine otherwise.

    Args:
        dst: Destination tile.
        src: Source tile, with the same partition dim as ``dst``.
        index: Engine-selection counter.
    """
    kernel_assert(
        src.shape[0] == dst.shape[0],
        f"Partition dim of src ({src.shape[0]}) must equal dst partition dim ({dst.shape[0]}).",
    )
    if index % 2 == 0:
        nisa.activation(dst=dst, data=src, op=nl.copy)
    else:
        nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
