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

"""CPU-only unit tests for the MLPConfig of the NeuroTile MLP CTE example.

NeuronCompiler builds the config of every kernel it can dispatch from sample
sizes (3 for an int) to test kernel dispatch, so constructing MLPConfig must
accept sizes that mlp_cte rejects.
"""

from nkilib_src.nkilib.experimental.neurotile.examples.kernels.mlp_cte.mlp_cte_nt import MLPConfig

from test.utils.pytest_test_metadata import pytest_marks


def _block_sizes(config):
    return (config.K_BLK, config.I_BLK, config.H_BLK, config.I_down_blk)


@pytest_marks(["neurotile"])
class TestMLPConfig:
    def test_accepts_sizes_smaller_than_a_tile(self):
        assert _block_sizes(MLPConfig(K=3, I=3, H=3)) == (1, 1, 1, 1)

    def test_derives_block_sizes(self):
        # run_mlp.py CONFIGS["small"], the config test_mlp_cte runs.
        assert _block_sizes(MLPConfig(K=512, I=512, H=512, bxs_subtile_count=4)) == (4, 1, 1, 4)
