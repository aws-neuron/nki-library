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

"""Shared per-block-size matmul configuration for the MXFP8 MoE fwd/bwd pair."""

from dataclasses import dataclass

import nki.language as nl

from ..matmul_mxfp8.matmul_mxfp8_config import MatmulMxfp8KernelConfig


@dataclass
class MXFP8MOEBlockMatmulConfig(nl.NKIObject):
    """One phase's matmul config for the blocks that cover ``block_size`` rows.

    Entries go in a phase's ``<phase>_block_configs`` (e.g. ``gate_up_block_configs``,
    ``phase3_block_configs``). Blocks of ``block_size`` rows (the call's block size,
    or a shortened dynamic last block) run ``config`` for that phase instead of the
    cache entry or the default. Leave M/K/N at 0; the kernel fills them and every
    other unset field.

    Args:
        block_size (int): Rows of the blocks this entry applies to.
        config (MatmulMxfp8KernelConfig): The phase's matmul config at that size.
    """

    block_size: int
    config: MatmulMxfp8KernelConfig
