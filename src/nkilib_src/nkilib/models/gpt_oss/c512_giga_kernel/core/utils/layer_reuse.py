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

"""HBM tensors shared by the decoder layers of one parity (VLLM_NEURON_MEGA_DGE_TBL_PARITY=1).

A DGE DMA names its HBM operand through the NEFF's DGE table: one entry per distinct tensor, numbered in the order
the DMAs first use them. A tensor that every layer allocates anew therefore adds one entry per layer. On trn3 a DMA
whose operand is resolved through an entry with index >= 128 at run time is slower, by about 1 us on a hardware DGE
queue and about 2.3 us on the software DGE. With the knob set, the per-layer tensors that DGE DMAs name are allocated
once per layer parity and reused, which keeps the table below 128 entries. The allocator already places the
per-layer copies of each of them on two addresses by parity, so the bytes moved are the same.
"""

import os
import re

import nki.language as nl

from .dma_names import get_dma_name_scope
from .kernel_assert import kernel_assert

_TENSORS: dict = {}


def parity_reuse_on() -> bool:
    return os.environ.get("VLLM_NEURON_MEGA_DGE_TBL_PARITY") == "1"


def reset_parity_tensors() -> None:
    """Forget the shared tensors. Called once per kernel trace."""
    _TENSORS.clear()


def scope_layer() -> int:
    """Decoder layer index of the active DMA-name scope ("L<n>_"), or -1 outside a layer."""
    m = re.match(r"L(\d+)_", get_dma_name_scope() or "")
    return int(m.group(1)) if m else -1


def layer_tensor(key: str, layer: int, shape, dtype, buffer, name: str = None):
    """nl.ndarray(shape, dtype, buffer, name), or with the knob set the one tensor of ``key`` for ``layer``'s parity.

    The first layer of each parity allocates the tensor under its own name; later layers of that parity get the same
    tensor back. ``layer`` < 0 (no layer scope) always allocates.
    """
    kw = {"name": name} if name is not None else {}
    if not parity_reuse_on() or layer < 0:
        return nl.ndarray(shape, dtype=dtype, buffer=buffer, **kw)
    k = (key, layer % 2)
    t = _TENSORS.get(k)
    if t is None:
        t = nl.ndarray(shape, dtype=dtype, buffer=buffer, **kw)
        _TENSORS[k] = t
    else:
        kernel_assert(
            tuple(t.shape) == tuple(shape) and t.dtype == dtype,
            f"DGE_TBL_PARITY: {key} reused with shape {shape} / {dtype}, first allocated as {t.shape} / {t.dtype}",
        )
    return t
