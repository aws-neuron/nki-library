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

"""How the sort kernels divide a call between the two programs of an LNC=2 launch: a range of rows per program,
or the blocks of one row shared through HBM."""

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import get_verified_program_sharding_info
from ._bitonic_plan import KV_DTYPES, KV_MIN_FREE, MAX_SPLIT_INDEX_BITS, P_MAX, next_pow2

# Shortest row a split sorts: two blocks of 128 partitions by KV_MIN_FREE words.
SPLIT_MIN_LEN = 2 * P_MAX * KV_MIN_FREE
# Rows that pad to at least this length are cut into four blocks instead of two.
SPLIT_FOUR_BLOCKS_LEN = 1 << 19


def program_info(kernel_name: str) -> tuple[int, int]:
    """(program count, this program's id) on axis 0; one or two programs (core_barrier pairs cores 0 and 1)."""
    _, n_prgs, prg_id = get_verified_program_sharding_info(kernel_name, (0, 1))
    kernel_assert(n_prgs in (1, 2), f"{kernel_name} runs as one or two programs (LNC=1 or 2), got {n_prgs}")
    return n_prgs, prg_id


def shard(tensor, n_prgs: int, row0: int, rows: int):
    """This program's rows of ``tensor`` (a dim-0 slice, which keeps its offset through ``ap`` and ``view``); one
    program keeps the whole tensor, and None stays None."""
    if tensor is None or n_prgs == 1:
        return tensor
    return tensor[row0 : row0 + rows]


def split_free(shape: tuple[int, int], dtype_name: str, n_prgs: int, values_only: bool, lengths: bool) -> int:
    """Block width F (128 to 1024 words per partition) when one row of at most 2**19 elements is sorted as blocks
    over the programs, else 0.

    Values-only rows keep their single network on one program (the block sort is slower there), and the long-row
    path takes neither lengths nor integer keys.
    """
    if n_prgs == 1 or shape[0] != 1 or values_only or lengths or dtype_name not in KV_DTYPES:
        return 0
    row_len = shape[1]
    if not SPLIT_MIN_LEN <= row_len <= 1 << MAX_SPLIT_INDEX_BITS:
        return 0
    padded = next_pow2(row_len)
    blocks = 4 if padded >= SPLIT_FOUR_BLOCKS_LEN else 2
    return padded // blocks // P_MAX
