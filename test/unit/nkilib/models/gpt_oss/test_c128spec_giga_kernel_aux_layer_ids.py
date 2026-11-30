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

"""Pin the c128spec GK's ``aux_layer_ids`` argument check.

None or an empty sequence means no aux output (the kernel then allocates and stores nothing), so both must resolve
to ``()``. Any other value must be distinct layer indices in ``[0, num_layers)``, and the order is kept because slot
``j`` of ``aux_out`` belongs to ``aux_layer_ids[j]``.
"""

import pytest
from nkilib_src.nkilib.models.gpt_oss.c128spec_giga_kernel.experimental.gpt_oss.gpt_oss_spec_decode_layer_dp_tp_ep import (  # noqa: E501
    _aux_layer_ids_tuple,
)


@pytest.mark.parametrize("aux_layer_ids", [None, (), []])
def test_no_aux_layers_resolve_to_empty(aux_layer_ids):
    assert _aux_layer_ids_tuple(aux_layer_ids, 36) == ()


@pytest.mark.parametrize(
    "aux_layer_ids, expected",
    [
        ((2, 18, 33), (2, 18, 33)),
        ([33, 2], (33, 2)),
        ((0,), (0,)),
        ((35,), (35,)),
    ],
)
def test_valid_aux_layers_keep_their_order(aux_layer_ids, expected):
    assert _aux_layer_ids_tuple(aux_layer_ids, 36) == expected


@pytest.mark.parametrize("aux_layer_ids", [(2, 2), (36,), (-1,), (0, 1, 0)])
def test_duplicate_or_out_of_range_aux_layers_fail(aux_layer_ids):
    with pytest.raises(AssertionError, match="must be distinct layer indices"):
        _aux_layer_ids_tuple(aux_layer_ids, 36)
