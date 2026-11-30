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

"""Ceiling division and program-sharding helpers shared by the GLM5.3 decode kernels."""

from typing import Optional, Tuple

import nki.language as nl


def get_program_sharding_info() -> Tuple[int, int, int]:
    """
    Get program sharding information for current execution.

    Returns:
        Tuple[int, int, int]: (grid_ndim, n_prgs, prg_id); (0, 1, 0) for a non-SPMD launch.
    """
    grid_ndim = nl.program_ndim()
    n_prgs, prg_id = (nl.num_programs(axes=0), nl.program_id(axis=0)) if grid_ndim != 0 else (1, 0)
    return grid_ndim, n_prgs, prg_id


def get_verified_program_sharding_info(
    kernel_name: str = "",
    allowed_ndims: Optional[Tuple[int, ...]] = None,
    max_sharding: Optional[int] = None,
) -> Tuple[int, int, int]:
    """
    Get program sharding information. The arguments name the caller's expectations; callers assert them.

    Returns:
        Tuple[int, int, int]: (grid_ndim, n_prgs, prg_id)
    """
    return get_program_sharding_info()


def div_ceil(n, d):
    """Return the smallest integer greater than or equal to n/d."""
    return (n + d - 1) // d
