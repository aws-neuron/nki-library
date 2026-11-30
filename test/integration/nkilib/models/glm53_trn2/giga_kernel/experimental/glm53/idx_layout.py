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

"""The indexer key cache's layout over a key group, host side.

By default key rank ``r`` holds positions ``[r * idx_keys, (r + 1) * idx_keys)``. Under the round-robin
layout (``DsaAttentionLayerConfig.idx_round_robin``, the gigakernel's at LNC2 with one sequence per CP
group) the keys are dealt like the MLA latent cache instead: blocks of ``block`` positions, round-robin
over the key group, so the keys a rank scores are the latent rows it holds.
"""


def rr_owner(position: int, block: int, ranks: int) -> int:
    """The key rank holding ``position``."""
    return (position // block) % ranks


def rr_local(position: int, block: int, ranks: int) -> int:
    """``position``'s row in its owner's cache."""
    return (position // (block * ranks)) * block + position % block


def rr_threshold(position: int, rank: int, block: int, ranks: int) -> int:
    """The last row of ``rank``'s cache at or below ``position``: its residency threshold, -1 if none.

    The kernel keeps rows ``<= threshold`` of a query at ``position``, which for the rows this rank owns
    is exactly the causal test ``key position <= position``.
    """
    full_block, offset = divmod(position, block)
    owned_blocks = (full_block + ranks - 1 - rank) // ranks
    rows = owned_blocks * block + (offset + 1 if full_block % ranks == rank else 0)
    return rows - 1
