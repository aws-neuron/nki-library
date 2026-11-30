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


"""
Shapes and builders shared by the GLM5.3 DSA indexer tests.

Every width is from the GLM5.3 config (zai-org/GLM-5.3 config.json, cross-checked against
transformers' configuration_glm_moe_dsa.py). The rank layout is the Trn2 decode gigakernel's: one
sequence per CP group, so a kernel sees ONE sequence's 8 speculative tokens and the slice of its key
cache one rank of the key group holds, with no batch axis.
"""

import numpy as np

GLM53_HIDDEN = 6144
INDEX_N_HEADS = 32
INDEX_HEAD_DIM = 128
INDEX_TOPK = 2048
Q_LORA = 2048
QK_ROPE = 64
NORM_EPS = 1e-6
ROPE_THETA = 8000000.0

SPEC = 8

KEY_SHARD = 8
"""Ranks of the key group at CP8. The indexer query projection is also column-sharded this many ways."""

TOKENS = SPEC
"""Query tokens a rank sees: one sequence's speculative tokens."""

KEYS_LOCAL = 32768
"""One rank's key slice at a 256K context over CP8, and the widest single ``nisa.topk`` the kernels issue."""

GLOBAL_CONTEXT = KEYS_LOCAL * KEY_SHARD

SNAKE_PARTITIONS = 16

ABBREVS = {
    "tokens": "t",
    "hidden": "h",
    "n_heads": "nh",
    "head_dim": "hd",
    "q_shard": "qs",
    "num_keys": "nk",
    "topk": "k",
    "key_base": "kb",
    "dtype": "dtype",
    "base_position": "pos",
}


def rand(shape, dtype=np.float32, std: float = 0.05):
    """Small-magnitude normal data, so the LayerNorm reciprocal and the score chain stay conditioned."""
    return (np.random.randn(*shape) * std).astype(dtype)


def rope_tables(tokens: int, rope_dim: int, theta: float = ROPE_THETA):
    """Real interleaved-RoPE tables, so cos^2 + sin^2 == 1 makes a wrong pairing show up as magnitude."""
    inv_freq = 1.0 / (theta ** (np.arange(rope_dim // 2, dtype=np.float32) * 2.0 / rope_dim))
    angles = np.outer(np.arange(tokens, dtype=np.float32), inv_freq)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
