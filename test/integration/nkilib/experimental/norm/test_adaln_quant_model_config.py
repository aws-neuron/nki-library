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

import os as _os

if _os.environ.get("SKIP_MODEL_TESTS"):
    raise ImportError("Model tests skipped via SKIP_MODEL_TESTS")

"""
AdaLN quantization model configuration data.

Config format: (batch, seqlen, hidden, lnc_degree, norm_type, quant_type, modulation, residual_mode,
lower_bound, dtype_mode)

Wan2.2-14B's DiT block (H = 5120) runs this kernel at three norm sites:
  norm1  LayerNorm + AdaLN modulation (1 + scale, shift) ahead of self-attention
  norm2  gated residual add of the self-attention output, then affine LayerNorm ahead of cross-attention
  norm3  plain residual add of the cross-attention output, then LayerNorm + modulation ahead of the FFN
Each site emits ROW FP8 for an FP8 projection or bf16 for the BF16 model path. The caller launches the
kernel once per batch element, so batch is always 1. AUTO picks OCP fp8 on TRN3 and NON_OCP elsewhere.

Per-rank seqlen. An 81-frame video has 21 latent frames; the VAE downsamples 8x spatially and the DiT
patchifies 1x2x2, so
  480p (832x480):  21 * (480/16) * (832/16) = 21 * 30 * 52 = 32760 tokens
  720p (1280x720): 21 * (720/16) * (1280/16) = 21 * 45 * 80 = 75600 tokens
Context parallelism splits the sequence across CP ranks (S / CP). With sequence parallelism (SP) on, the
norms run on the TP shard, ceil(S / CP / TP); with SP off they run on the full CP shard, S / CP.

  resolution  TP x CP   SP on (shipped)   SP off
  480p        4 x 8     1024              4095
  480p        8 x 4     1024              8190
  720p        4 x 8     2363              9450
  720p        8 x 4     2363              18900

The shipped configs run SP on, so 1024 and 2363 cover every site there. The SP-off shards are the long
cases; 32760 (480p with no CP) sits at MAX_S = 32768. Several shapes end in a ragged token tile
(4095 % 128 = 127, 9450 % 128 = 106, 18900 % 128 = 84, 2363 % 128 = 59), and 2363 and 4095 are odd, so
they also exercise the LNC2 remainder shard.

The H = 16384 rows (LayerNorm, and RMSNorm with mul for ROW and bf16 output) are the MAX_H boundary
with the largest SBUF footprint. SBUF use is per 128-token tile, so a longer sequence at that width adds
tiles but not footprint, and S = 512 is enough to cover it.
"""

from nkilib_src.nkilib.core.utils.common_types import DtypeMode, NormType, QuantizationType

from test.utils.common_dataclasses import ModelTestType

_LN = NormType.LAYER_NORM
_RMS = NormType.RMS_NORM
_ROW = QuantizationType.ROW
_NONE = QuantizationType.NONE
_AUTO = DtypeMode.AUTO

# fmt: off
_WAN2_2_14B_OPTIMAL: list[tuple] = [
    # SP on, 480p (TP4 x CP8 and TP8 x CP4): every norm site.
    (1, 1024, 5120, 2, _LN, _ROW, True, "none", 0.0, _AUTO),     # norm1
    (1, 1024, 5120, 2, _LN, _ROW, True, "gated", 0.0, _AUTO),    # norm2
    (1, 1024, 5120, 2, _LN, _ROW, True, "plain", 0.0, _AUTO),    # norm3
    (1, 1024, 5120, 2, _LN, _NONE, True, "none", 0.0, _AUTO),    # norm1, BF16 model path
    # SP on, 720p (TP4 x CP8 and TP8 x CP4): every norm site.
    (1, 2363, 5120, 2, _LN, _ROW, True, "none", 0.0, _AUTO),     # norm1
    (1, 2363, 5120, 2, _LN, _ROW, True, "gated", 0.0, _AUTO),    # norm2
    (1, 2363, 5120, 2, _LN, _ROW, True, "plain", 0.0, _AUTO),    # norm3
    # SP off: the full CP shard.
    (1, 4095, 5120, 2, _LN, _ROW, True, "gated", 0.0, _AUTO),    # 480p TP4 x CP8, norm2
    (1, 9450, 5120, 2, _LN, _ROW, True, "gated", 0.0, _AUTO),    # 720p TP4 x CP8, norm2
    (1, 9450, 5120, 2, _LN, _NONE, True, "none", 0.0, _AUTO),    # 720p TP4 x CP8, norm1, BF16
    (1, 18900, 5120, 2, _LN, _ROW, True, "gated", 0.0, _AUTO),   # 720p TP8 x CP4, norm2
    (1, 18900, 5120, 2, _LN, _NONE, True, "none", 0.0, _AUTO),   # 720p TP8 x CP4, norm1, BF16
    (1, 32760, 5120, 2, _LN, _ROW, True, "gated", 0.0, _AUTO),   # 480p, no CP: MAX_S boundary
    # MAX_H boundary.
    (1, 512, 16384, 2, _LN, _ROW, True, "gated", 0.0, _AUTO),
    (1, 512, 16384, 2, _RMS, _ROW, True, "gated", 0.0, _AUTO),
    (1, 512, 16384, 2, _RMS, _NONE, True, "gated", 0.0, _AUTO),
]
# fmt: on

adaln_quant_model_configs: dict[ModelTestType, list] = {
    ModelTestType.TIER0: [],
    ModelTestType.OPTIMAL: _WAN2_2_14B_OPTIMAL,
    ModelTestType.GENERALITY: [],
}
