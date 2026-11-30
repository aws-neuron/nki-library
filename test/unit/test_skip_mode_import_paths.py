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
"""SkipMode is defined once, in core.utils.common_types, and its earlier import paths re-export it.

moe_cte callers import SkipMode from core.moe.moe_cte, core.moe.moe_cte.moe_cte or moe_cte_utils, and qkv
callers from core.utils.common_types; all must get the same class, so one SkipMode works with either kernel.
"""

import nkilib_src.nkilib.core.moe.moe_cte as moe_cte
import nkilib_src.nkilib.core.moe.moe_cte.moe_cte_utils as moe_cte_utils
import nkilib_src.nkilib.core.qkv.qkv as qkv
from nkilib_src.nkilib.core.moe.moe_cte.moe_cte import SkipMode as moe_cte_module_skip_mode
from nkilib_src.nkilib.core.utils.common_types import SkipMode


def test_skip_mode_import_paths_resolve_to_one_class():
    assert moe_cte.SkipMode is SkipMode
    # The package attribute moe_cte is the kernel, so the module is reached with from-import, as callers do.
    assert moe_cte_module_skip_mode is SkipMode
    assert moe_cte_utils.SkipMode is SkipMode
    assert qkv.SkipMode is SkipMode
    assert "SkipMode" in moe_cte.__all__


def test_skip_mode_defaults():
    skip = SkipMode()
    assert (skip.skip_token, skip.skip_weight) == (False, False)
    skip = SkipMode(skip_token=True)
    assert (skip.skip_token, skip.skip_weight) == (True, False)
