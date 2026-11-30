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
Shapes and data builders shared by the GLM5.3 MLA decode projection test files.

The constants are the Trn2 decode gigakernel's per-rank shapes. A CP group of 8 ranks (CP8, or the CP4
pair's 4 ranks times its 2-way head split) holds one sequence's 8 speculative rows, and the attention
layer gathers them over that token group:

    hidden = 6144, COMPLETE on every rank -- the column shard splits outputs, not the contraction
    T = 8 query rows of the token group
    q_lora_rank = 2048, column-sharded over the token group of 8 -> 256 columns per rank
    kv_row_dim  = 576 = k_pe(64) + kv_latent(512), column-sharded 8 ways -> 72 columns per rank
    Nh = 8 query heads per rank for the up-projection and absorb
    o_proj at TP16: 4 heads per rank, 16 tokens at CP8 and 32 at CP4, half of hidden per LNC2 program
"""

import numpy as np

GLM53_HIDDEN = 6144
GLM53_HIDDEN_HEADS = 64
TOKEN_GROUP = 8
TOKENS = 8
HEADS = 8
OPROJ_TP = 16
OPROJ_HEADS = GLM53_HIDDEN_HEADS // OPROJ_TP  # 4

# All five widths below are from the GLM5.3 config (zai-org/GLM-5.3 config.json, and the defaults in
# transformers' configuration_glm_moe_dsa.py). They are NOT DeepSeek-V3's: qk_nope is 192 rather than
# 128, v_head_dim is 256 rather than 128, and q_lora_rank is 2048 rather than 1536. Two of those
# exceed P_MAX, so the absorbs tile across partitions -- see num_nope_tiles / num_v_tiles.
Q_LORA = 2048
KV_LORA = 512
QK_NOPE = 192
QK_ROPE = 64
V_HEAD_DIM = 256
QK_HEAD_DIM = QK_NOPE + QK_ROPE  # 256, so softmax_scale = 256 ** -0.5 = 0.0625 exactly
KV_ROW = QK_ROPE + KV_LORA  # 576

ROPE_THETA = 8000000.0
"""config.rope_parameters.rope_theta. GLM5.3 uses 8e6, not the 1e4 DeepSeek and Llama use."""

SOFTMAX_SCALE = QK_HEAD_DIM**-0.5
"""
modeling_glm_moe_dsa.py: ``yarn_apply_mscale(config.rope_parameters, qk_head_dim ** -0.5)``.

The config's ``rope_type`` is "default" and it carries no ``factor``, so yarn_apply_mscale returns
its argument untouched and there is NO mscale. The scale is therefore exactly 256 ** -0.5 = 0.0625.
"""

Q_LORA_SHARD = Q_LORA // TOKEN_GROUP  # 256
KV_ROW_SHARD = KV_ROW // TOKEN_GROUP  # 72

P_MAX = 128

ABBREVS = {
    "tokens": "t",
    "hidden": "h",
    "q_lora_shard": "qls",
    "kv_row_shard": "kvs",
    "n_heads": "nh",
    "hidden_shard": "hs",
    "dtype": "dtype",
    "pair_sbuf": "pair",
    "query_in_sbuf": "qsb",
    "sbuf_path": "sbuf",
    "norm": "norm",
}


def rand(shape, dtype=np.float32, std: float = 0.05):
    """
    Small-magnitude normal data.

    The std matters: these kernels chain an RMSNorm reciprocal into a two-stage projection, and
    unit-variance inputs push the bf16 accumulation far enough that a real error and the dtype's own
    rounding become indistinguishable at the tolerances the suite uses.
    """
    return (np.random.randn(*shape) * std).astype(dtype)


def rope_tables(tokens: int, rope_dim: int, theta: float = ROPE_THETA):
    """
    Builds a REAL interleaved-RoPE cos/sin pair rather than random data.

    ``cos^2 + sin^2 == 1`` makes the rotation norm-preserving, so a wrong even/odd pairing shows up as
    a magnitude change instead of hiding inside random noise -- which is the one bug in this path that
    a shape check cannot catch.
    """
    inv_freq = 1.0 / (theta ** (np.arange(rope_dim // 2, dtype=np.float32) * 2.0 / rope_dim))
    angles = np.outer(np.arange(tokens, dtype=np.float32), inv_freq)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
