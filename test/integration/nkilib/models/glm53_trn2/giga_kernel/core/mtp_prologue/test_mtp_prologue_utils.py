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

"""Input builder for the GLM5.3 MTP-layer prologue kernel tests."""

import neuron_dtypes as dt
import nki.language as nl
import numpy as np

RMS_NORM_EPS = 1e-5
"""GLM5.3's ``config.rms_norm_eps``, shared by ``enorm`` and ``hnorm``."""

_WEIGHT_STD = 0.02
"""Standard deviation of the generated ``eh_proj`` weight. Small on purpose: a 12288-long bf16 dot
product built from N(0, 1) weights produces values whose relative error is dominated by
cancellation, which would measure the test data rather than the kernel."""

_GAMMA_STD = 0.02
"""RMSNorm gammas are generated as ``1 + N(0, _GAMMA_STD)`` rather than N(0, 1). A trained gamma
sits near 1, and a zero-mean gamma would scale both normed halves down to noise before the
projection ever runs."""

_BASE_POSITION = 65537
"""Absolute position of the first token slot. Non-zero and large, because that is what a decode
replay looks like: the MTP layer's ``positions == 0`` mask is dead in production and only the
``zero_position`` arm exercises it."""


def build_mtp_prologue(tokens, hidden, zero_position=False, in_dtype=nl.bfloat16, shard_degree=1, shard_rank=0):
    """Build input tensors for the GLM5.3 MTP-layer prologue kernel.

    Every tensor is bf16 except ``positions``, matching the checkpoint: ``model.layers.78`` is in
    ``quantization_config.exclude`` in full, and the safetensors header gives ``eh_proj.weight`` as
    ``BF16 [6144, 12288]`` and both norm weights as ``BF16 [6144]``.

    Shapes, matching the kernel and its torch reference:
        inputs_embeds    [T, H]
        previous_hidden  [T, H]
        positions        [T, 1]   int32
        enorm/hnorm      [1, H]
        eh_proj          [2H, H_out]  -- the checkpoint's [H, 2H] TRANSPOSED, as the store builder
                                        emits, then column-sliced when ``shard_degree > 1``

    Args:
        tokens: Rows T: S at a later draft step, 8 S at MTP_0 (S = 1 at CP8, 2 at the CP4 pair).
        hidden: Hidden dimension H, a multiple of 128.
        zero_position: If True, put slot 0 at position 0 so the embedding-mask branch is taken.
            Every other slot keeps a realistic non-zero position.
        in_dtype: Dtype of every non-position tensor.
        shard_degree: N for a column shard of ``eh_proj``. 1 replicates (the host-side reference
            check only). 8 is the gigakernel's query group, whose ranks share their token rows. The
            FULL weight is generated from
            the same seed at every degree, so a shard is a slice of the very same numbers -- which is
            what makes the sharded and replicated arms comparable at all.
        shard_rank: which of the ``shard_degree`` column slices to build.

    Returns:
        dict of kernel inputs, keyed by the kernel's parameter names.
    """
    np.random.seed(42)
    if hidden % shard_degree:
        raise ValueError(f"hidden {hidden} must divide by shard_degree {shard_degree}")
    if not 0 <= shard_rank < shard_degree:
        raise ValueError(f"shard_rank {shard_rank} outside [0, {shard_degree})")

    embeds = np.random.normal(0, 1.0, size=(tokens, hidden)).astype(np.float32)
    previous_hidden = np.random.normal(0, 1.0, size=(tokens, hidden)).astype(np.float32)
    enorm_w = (1.0 + np.random.normal(0, _GAMMA_STD, size=(1, hidden))).astype(np.float32)
    hnorm_w = (1.0 + np.random.normal(0, _GAMMA_STD, size=(1, hidden))).astype(np.float32)
    eh_proj_w = np.random.normal(0, _WEIGHT_STD, size=(2 * hidden, hidden)).astype(np.float32)

    positions = (_BASE_POSITION + np.arange(tokens)).astype(np.int32).reshape(tokens, 1)
    if zero_position:
        positions[0, 0] = 0

    # Column slice, taken AFTER generating the whole weight: contiguous columns per rank, matching
    # what an AllGather over the token group concatenates back together.
    h_out = hidden // shard_degree
    eh_proj_w = eh_proj_w[:, shard_rank * h_out : (shard_rank + 1) * h_out]

    return {
        "inputs_embeds": dt.static_cast(embeds, in_dtype),
        "previous_hidden": dt.static_cast(previous_hidden, in_dtype),
        "positions": positions,
        "enorm_weights": dt.static_cast(enorm_w, in_dtype),
        "hnorm_weights": dt.static_cast(hnorm_w, in_dtype),
        "eh_proj_weights": dt.static_cast(eh_proj_w, in_dtype),
        "eps": RMS_NORM_EPS,
    }
