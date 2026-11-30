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

"""Root package for the self-contained GPT-OSS C128 GIGA kernel.

Only the modules the GIGA kernel transitively imports are present, re-rooted
here under a dedicated package name. The real nkilib root __init__
(bundled/standalone swap logic) is intentionally NOT copied so this package
stays isolated, self-contained, and free of collisions with the real nkilib.
"""

# Every VLLM_NEURON_MEGA_* variable this package reads at trace time.
#
# A harness pins ALL of these to "unset" before applying a run's recorded metadata, so that no
# ambient shell value can silently change what is traced. A flag MISSING from this tuple therefore
# leaks from the environment and makes the run unreproducible -- so this list must stay complete,
# not merely cover the flags a given experiment happens to sweep.
#
# Derived mechanically (every read spells the full literal prefix, so a source grep is exact):
#   grep -rhoE '"VLLM_NEURON_MEGA_[A-Z0-9_]+"' <this package> | sort -u
# Re-run that after adding a flag. NOTE this is a superset of the c128 tuple: the flags below
# beyond c128's 21 are the C512 DMA-ordering and MoE-staging knobs.
KERNEL_ENV_FLAGS = (
    "ABT_DMA_ENGINE",
    "ABT_PREWARM_XLAYER",
    "ABT_REUSE",
    "ABT_VIDX_DEBUG",
    "AFFINITY_DMA_ENGINE",
    "AFF_EM_FLAT",
    "AFF_EM_STORE_ENGINE",
    "AFF_EXPERT_MAJOR",
    "AG3_CC_STREAM",
    "AG3_CC_STREAM_AFTER_AG2",
    "AG_DST_PINGPONG",
    "ATTN_INPUT_GUARD",
    "BLK_IDX_PREWARM",
    "CONST_MEMSET_OPT",
    "DGE_TBL_PARITY",
    "DIRECT_AFF_FIND",
    "DIRECT_AFF_FIND_EM",
    "DLOC_STATIC_ONLY",
    "DLOC_TOKEN_COUNTER",
    "DMA_POLICY",
    "DOWNW_SWDGE",
    "DOWN_FP8_EVICT",
    "DOWN_PREFETCH",
    "DOWN_SCALE_HFOLD",
    "DOWN_W_DMA_ENGINE",
    "DOWN_W_XLAYER_PREFETCH",
    "ENGINE_PIN_REF",
    "EXP_ACCUM_ONCE",
    "EXP_ACT_NOREDUCE",
    "EXP_ACT_PRESUB",
    "EXP_ACT_REV",
    "EXP_ACT_SPLIT",
    "EXP_TP_FGBG",
    "EXP_TP_PINGPONG",
    "FA_TILE_SIZE",
    "FIND_COUNT_ENGINE",
    "FP8_RS",
    "FP8_RS_AT_SRC",
    "FP8_RS_SCALE",
    "FUSE_AG",
    "FUSE_RESID2",
    "GATE_UP_PREFETCH",
    "GATE_W_DMA_ENGINE",
    "HANDOFF_STATIC_DMA",
    "HOIST_MASK",
    "KSB_NOALIAS",
    "KVQ_SCALE_ONCE",
    "KV_CONST_CACHE",
    "KV_SINGLE_PASS",
    "KV_UPDATE",
    "KV_V_STORE_ENGINE",
    "LNC1_CCDST_SHARED_ONLY",
    "MASK_DMA_ENGINE_OVERRIDE",
    "MASK_PREFETCH",
    "MOE_CLAMP_STT",
    "MOE_DEFER_GATE",
    "MOE_NO_DEAD_4H",
    "MOE_OUT_PRIVATE",
    "MOE_OVF_PREFETCH",
    "MOE_PIN_AFFINITY",
    "MOE_SBUF_COLLECTIVE",
    "MOE_SKIP_PADS",
    "MOE_STATIC_POS_EARLY",
    "MOE_STATIC_PRE",
    "MOE_UPW_2DMA",
    "MOE_UPW_DGE",
    "MOE_UPW_PRELOOP",
    "MOE_WEIGHTS_UPFRONT",
    "MOE_W_STATIC_ANCHOR",
    "MOE_ZHT",
    "MOE_ZHT_M2",
    "NORM_DMA_ENGINE",
    "PACKED_QK_ROPE",
    "PQ_SCALE_COMPACT",
    "PREQUANT_AFF16",
    "PREQUANT_XPOSE_COPY_ENGINE",
    "PREZERO_ON_ACT",
    "PREZERO_OUTPUT",
    "PREZERO_XLAYER",
    "PREZERO_XLAYER_LAYERS",
    "PV_GROUP_DEPS",
    "PV_SWAP_PIPELINE",
    "QKV_I_TILE_DIV",
    "QK_TIMESTEP_ORDER",
    "RANK_ID_DMA_ENGINE",
    "RESID_P128",
    "ROUTERW_DMA_ENGINE",
    "ROUTER_FUSE",
    "SBUF_ATTN_RS",
    "SBUF_INTERLAYER",
    "SCALE_PACK64",
    "SCALE_PACK64_EXT",
    "SPLIT_WEIGHT_LOADS",
    "STAGE_DMA_ENGINE",
    "STITCH_ON_ACT",
    "UPW_ODD_SPLIT",
    "UP_W_DMA_ENGINE",
    "VACTIVE_DMA_ENGINE",
    "VACTIVE_ONCHIP",
    "VACTIVE_SB_SRC",
    "VACTIVE_SWAP_HBM",
    "V_NATURAL_IDX",
    "WOUT_BIAS_PSUM_INIT",
    "WOUT_BIAS_SHUFFLE",
    "WOUT_DEP",
    "WOUT_DEP_DEBUG",
    "WOUT_DMA_ENGINE",
    "WOUT_DMA_ENGINE_OVERRIDE",
    "WOUT_EVICT_VECTOR",
    "WOUT_MERGE_HEADS",
    "WQKV_PREFETCH",
    "WQKV_PREFETCH_LATE",
)

# The value a test harness must assume for a flag above when a run leaves it unset, where that
# differs from the c128 reading the harness's input generators use (an explicit
# VLLM_NEURON_MEGA_<FLAG> always wins).
#
# SCALE_PACK64 is "1": unlike c128's C512 sibling at the time the gate was written, THIS package
# does have a PACK64 gate/up-scale path and defaults it ON (see
# core/moe/moe_tkg/gate_up_projection_mx.py). PACK64 is a co-design with the HBM layout, not a
# reinterpretation of it, so a fixture must be remapped to [E_L, 2, 64, H/512, I/4] to be fed here.
HARNESS_DEFAULTS = {"SCALE_PACK64": "1"}
