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


# core.moe.moe_cte imports bwmm_shard_on_block_v2 from this package, and
# bwmm_shard_on_block_v2 imports core.moe.moe_cte.moe_cte_utils. Load the CTE
# package first so that importing bwmm_shard_on_block_v2 directly does not
# reach core.moe.moe_cte while bwmm_shard_on_block_v2 is half initialized.
from ....core.moe import moe_cte  # noqa: F401
