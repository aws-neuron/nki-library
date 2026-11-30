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

"""The indirect kernel moved to ms_deformable_attention_indirect; its public names keep resolving at the old path."""

import pytest
from nkilib_src.nkilib.experimental.deformable_attention import ms_deformable_attention as router
from nkilib_src.nkilib.experimental.deformable_attention import ms_deformable_attention_indirect as indirect

_MOVED = ["INDEX_ALIGN", "FP32_EXACT_INT_MAX", "MSDeformAttnConfig"]


@pytest.mark.parametrize("name", _MOVED)
def test_moved_names_are_the_same_objects_at_the_old_path(name):
    assert getattr(router, name) is getattr(indirect, name)


def test_moved_names_are_star_exported_from_the_old_path():
    # The module has no __all__, so a star import exports every public name in it, re-exports included.
    assert not hasattr(router, "__all__")
    namespace = {}
    exec(f"from {router.__name__} import *", namespace)
    for name in _MOVED + ["ms_deformable_attention"]:
        assert namespace[name] is getattr(router, name)
