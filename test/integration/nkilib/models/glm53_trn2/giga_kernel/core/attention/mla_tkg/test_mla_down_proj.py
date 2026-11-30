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

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_down_proj import (
    mla_decode_down_proj,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_proj_torch import (
    mla_decode_down_proj_torch_ref,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.test_mla_proj_utils import (
    ABBREVS,
    GLM53_HIDDEN,
    KV_ROW,
    KV_ROW_SHARD,
    Q_LORA,
    Q_LORA_SHARD,
    TOKENS,
    rand,
)
from test.integration.nkilib.models.glm53_trn2.giga_kernel.kernel_test_utils import publish_shared
from test.utils.common_dataclasses import TKG_INFERENCE_ARGS, CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

down_proj_ref = torch_ref_wrapper(mla_decode_down_proj_torch_ref)


@nki.jit
def _down_proj_pair_sbuf(hidden_states, wq_a, wkv_a, input_norm_w=None, norm_eps=1e-6):
    """``mla_decode_down_proj`` as the attention layer calls it: SBUF hidden, both outputs in one SBUF tile."""
    tokens, hidden = hidden_states.shape
    hidden_sb = nl.ndarray((128, hidden), dtype=hidden_states.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=hidden_sb[0:tokens, 0:hidden], src=hidden_states[0:tokens, 0:hidden])
    pair = nl.ndarray((tokens, wq_a.shape[1] + wkv_a.shape[1]), dtype=hidden_states.dtype, buffer=nl.sbuf)
    q_latent, kv_row = mla_decode_down_proj(
        hidden_sb[0:tokens, 0:hidden], wq_a, wkv_a, input_norm_w=input_norm_w, norm_eps=norm_eps, out_pair_sbuf=pair
    )
    return publish_shared(q_latent), publish_shared(kv_row)


def _down_proj_pair_sbuf_ref(hidden_states, wq_a, wkv_a, input_norm_w=None, norm_eps=1e-6):
    return mla_decode_down_proj_torch_ref(hidden_states, wq_a, wkv_a, input_norm_w=input_norm_w, norm_eps=norm_eps)


down_proj_pair_ref = torch_ref_wrapper(_down_proj_pair_sbuf_ref)

# fmt: off
DOWN_PROJ_PARAM_NAMES = "tokens, hidden, q_lora_shard, kv_row_shard, dtype, pair_sbuf, norm"
DOWN_PROJ_PARAMS = [
    # tokens, hidden, q_lora_shard, kv_row_shard, dtype, pair_sbuf, norm
    #
    # 1. The gigakernel's call: the token group's 8 rows, both outputs column-sharded over the group,
    #    landing side by side in one SBUF tile (one fused [hidden, q + kv] pass), no input norm.
    (TOKENS, GLM53_HIDDEN, Q_LORA_SHARD, KV_ROW_SHARD, "bfloat16", True, False),
    # 2. The same shard to HBM, with the optional input norm folded in.
    (TOKENS, GLM53_HIDDEN, Q_LORA_SHARD, KV_ROW_SHARD, "bfloat16", False, True),
    # 3. UNSHARDED control. Passing the full output widths must be the same kernel with no special
    #    case, which is the claim that the shard degree is implied by the weight rather than baked in.
    (TOKENS, GLM53_HIDDEN, Q_LORA, KV_ROW, "bfloat16", False, True),
    # 4. A single token, so the degenerate one-partition case stays honest.
    (1, GLM53_HIDDEN, Q_LORA_SHARD, KV_ROW_SHARD, "bfloat16", True, True),
]
# fmt: on

DOWN_PROJ_ALL_PARAMS = [pytest.param(*c, marks=pytest.mark.fast) for c in DOWN_PROJ_PARAMS]


@pytest_test_metadata(name="GLM53 MLA Decode Down Projections")
@pytest_marks(["attention", "mla", "tkg", "glm53"])
class TestGlm53MlaDecodeDownProj:
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(DOWN_PROJ_PARAM_NAMES, DOWN_PROJ_ALL_PARAMS, abbrevs=ABBREVS)
    def test_mla_decode_down_proj(
        self,
        test_manager: Orchestrator,
        tokens: int,
        hidden: int,
        q_lora_shard: int,
        kv_row_shard: int,
        dtype,
        pair_sbuf: bool,
        norm: bool,
        platform_target,
    ):
        """The two column-sharded down-projections that open the layer (see DOWN_PROJ_PARAMS)."""
        np.random.seed(42)
        np_dtype = np.dtype(dtype)

        def build(_config):
            inputs = {
                "hidden_states": rand((tokens, hidden), np_dtype),
                "wq_a": rand((hidden, q_lora_shard), np_dtype),
                "wkv_a": rand((hidden, kv_row_shard), np_dtype),
            }
            if norm:
                # Centred on 1.0, as a trained RMSNorm gain is. A zero-centred gamma would let a
                # sign error in the norm pass unnoticed.
                inputs["input_norm_w"] = rand((1, hidden), np.float32, std=0.1) + 1.0
            return inputs

        def output_tensor_descriptor(ki):
            # Order must match the kernel's return tuple. Both outputs are PARTIAL: the caller
            # AllGathers them before anything downstream can normalize.
            io_dtype = ki["hidden_states"].dtype
            return {
                "q_latent_shard": np.zeros((tokens, q_lora_shard), dtype=io_dtype),
                "kv_row_shard": np.zeros((tokens, kv_row_shard), dtype=io_dtype),
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_down_proj_pair_sbuf if pair_sbuf else mla_decode_down_proj,
            torch_ref=down_proj_pair_ref if pair_sbuf else down_proj_ref,
            kernel_input_generator=build,
            output_tensor_descriptor=output_tensor_descriptor,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
            rtol=3e-2,
            atol=1e-2,
            inference_args=TKG_INFERENCE_ARGS,
        )
