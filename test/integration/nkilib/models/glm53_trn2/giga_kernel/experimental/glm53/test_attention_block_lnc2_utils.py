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

"""Input helpers for the Trn2/LNC2 DSA attention component tests."""

import ml_dtypes
import numpy as np
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_constants import (
    MASK_BOUND,
    P_MAX,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.kv_row_layout import ROW_BYTES

from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.test_attention_block_utils import (
    DsaAttentionLayerConfig,
    _replica_groups,
    build_dsa_attention_layer_inputs,
)


def _residency_mask(num_keys: int, num_tokens: int, key_base: int, base_position: int) -> np.ndarray:
    """
    NumPy mirror of ``indexer_residency_mask`` for the component input builders.

    The kernel takes the additive key-residency mask as an INPUT rather than deriving the
    threshold itself, so a standalone component has to supply it. Layout is the kernel's:
    ``[P_MAX, (num_keys / P_MAX) * num_tokens]`` fp32, key-major, with each key's value repeated
    once per query token. ``0.0`` keeps a key, ``-MASK_BOUND`` drops it.
    """
    assert num_keys % P_MAX == 0, f"num_keys={num_keys} must be a multiple of {P_MAX}"  # noqa: S101
    n_tiles = num_keys // P_MAX
    # key_pos[p, tile] = key_base + tile * P_MAX + p
    key_pos = key_base + np.arange(n_tiles, dtype=np.int64)[None, :] * P_MAX + np.arange(P_MAX, dtype=np.int64)[:, None]
    dropped = (key_pos >= base_position).astype(np.float32) * np.float32(-MASK_BOUND)
    return np.repeat(dropped[:, :, None], num_tokens, axis=2).reshape(P_MAX, n_tiles * num_tokens)


def build_small_trn2_inputs(cfg: DsaAttentionLayerConfig, rank_id: int) -> dict:
    """Build the small-shape correctness input with the additive key-residency mask."""
    inputs = dict(build_dsa_attention_layer_inputs(cfg, rank_id))
    # The kernel takes the additive key-residency mask as an input; mirror the call it would
    # otherwise make itself, indexer_residency_mask(idx_positions, idx_keys, spec, key_base=0).
    inputs["idx_mask_add"] = _residency_mask(
        cfg.idx_keys,
        cfg.spec,
        0,
        int(np.asarray(inputs["idx_positions"]).reshape(-1)[0]),
    )
    return inputs


def exact_production_compile_config() -> DsaAttentionLayerConfig:
    """Return the LNC2 production topology: DP2 x CP4 x token16, T_shard 2, TP16, 64 ranks per group."""
    return DsaAttentionLayerConfig(
        ranks=128,
        dp_size=2,
        cp_degree=4,
        head_shard=1,
        oproj_tp=16,
    )


def build_exact_production_compile_inputs(rank_id: int = 0, cfg: DsaAttentionLayerConfig | None = None) -> dict:
    """Allocate one rank's exact production shapes for the given topology (LNC2 by default)."""
    cfg = cfg if cfg is not None else exact_production_compile_config()
    coords = cfg.coords(rank_id)
    bf16 = ml_dtypes.bfloat16

    def b(shape):
        return np.zeros(shape, dtype=bf16)

    def f(shape):
        return np.zeros(shape, dtype=np.float32)

    def i(shape, value=0):
        return np.full(shape, value, dtype=np.int32)

    groups = _replica_groups(cfg)
    block_table = i((cfg.num_seqs_local, cfg.table_width), -1)
    block_table[:, 1:] = np.arange(cfg.num_blocks, dtype=np.int32).reshape(
        cfg.num_seqs_local,
        cfg.local_blocks_per_seq,
    )
    cp_shift = (cfg.cp_degree - coords["cp"]) * cfg.block_size
    key_base = coords["key_rank"] * cfg.idx_keys
    heads_per_wq_b_shard = cfg.num_heads // (cfg.num_heads * cfg.qk_head_dim // cfg.wq_b_shard)

    return {
        "x_shard": b((cfg.t_shard, cfg.hidden)),
        "input_norm_w": f((1, cfg.hidden)),
        "wq_a": b((cfg.hidden, cfg.q_lora_shard)),
        "wkv_a": b((cfg.hidden, cfg.kv_row_shard)),
        "q_norm_w": f((1, cfg.q_lora_rank)),
        "kv_norm_w": f((1, cfg.kv_lora_rank)),
        "wq_b": b((cfg.q_lora_rank, cfg.wq_b_shard)),
        "q_absorb_w": b(
            (
                heads_per_wq_b_shard,
                cfg.qk_nope_head_dim,
                cfg.kv_lora_rank,
            )
        ),
        "out_absorb_w": b((cfg.kv_lora_rank, cfg.nh_out, cfg.v_head_dim)),
        "o_proj_w": b((cfg.nh_out * cfg.v_head_dim, cfg.hidden)),
        "cos": f((cfg.t_local, cfg.qk_rope_head_dim // 2)),
        "sin": f((cfg.t_local, cfg.qk_rope_head_dim // 2)),
        "idx_wq_b": b((cfg.q_lora_rank, cfg.idx_q_shard)),
        "idx_wk": b((cfg.hidden, cfg.idx_head_dim)),
        "idx_k_norm_w": f((1, cfg.idx_head_dim)),
        "idx_k_norm_b": f((1, cfg.idx_head_dim)),
        "idx_weights_proj": b((cfg.hidden, cfg.idx_n_heads)),
        "idx_cos": f((cfg.spec, cfg.idx_rope_dim // 2)),
        "idx_sin": f((cfg.spec, cfg.idx_rope_dim // 2)),
        "kv_cache.must_alias_input": np.zeros(
            (cfg.num_blocks, 1, cfg.block_size, ROW_BYTES),
            dtype=np.uint8,
        ),
        "kv_new_slot_mapping": i((cfg.num_seqs_local, cfg.spec), -1),
        "block_table": block_table,
        "positions": np.arange(cfg.t_local, dtype=np.int32) + cp_shift,
        "idx_k_cache.must_alias_input": b((cfg.idx_keys, cfg.idx_head_dim)),
        "idx_new_slot_mapping": i((cfg.spec,), -1),
        "idx_positions": np.arange(cfg.spec, dtype=np.int32) - key_base,
        "idx_mask_add": _residency_mask(cfg.idx_keys, cfg.spec, 0, int(np.arange(cfg.spec)[0]) - key_base),
        "key_offset": i((1, 1), key_base),
        "cp_pos_offset": i((1, 1), cp_shift),
        "oproj_replica_group": groups["oproj"],
        "token_replica_group": groups["token"],
        "cp_replica_group": groups["cp"],
        "key_replica_group": groups["key"],
        "cp_degree": cfg.cp_degree,
        "head_shard": cfg.head_shard,
        "token_shard": cfg.token_shard,
        "key_size": cfg.key_size,
        "num_heads": cfg.num_heads,
        "qk_nope_head_dim": cfg.qk_nope_head_dim,
        "qk_rope_head_dim": cfg.qk_rope_head_dim,
        "kv_lora_rank": cfg.kv_lora_rank,
        "idx_n_heads": cfg.idx_n_heads,
        "idx_rope_dim": cfg.idx_rope_dim,
        "index_topk": cfg.index_topk,
        "spec": cfg.spec,
        "softmax_scale": cfg.softmax_scale,
        "kv_scale": cfg.kv_scale,
        "input_norm_eps": 1e-5,
        "latent_norm_eps": 1e-6,
        "idx_norm_eps": 1e-6,
    }
