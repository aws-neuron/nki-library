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
import nki.language as nl
import numpy as np
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_out_proj import (
    load_ctx_transposed,
    mla_decode_out_proj,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_proj_constants import get_out_proj_shape
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_proj_torch import (
    mla_decode_out_proj_torch_ref,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.test_mla_proj_utils import (
    ABBREVS,
    GLM53_HIDDEN,
    HEADS,
    KV_LORA,
    OPROJ_HEADS,
    V_HEAD_DIM,
    rand,
)
from test.integration.nkilib.models.glm53_trn2.giga_kernel.kernel_test_utils import publish_shared
from test.utils.common_dataclasses import TKG_INFERENCE_ARGS, CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

out_proj_ref = torch_ref_wrapper(mla_decode_out_proj_torch_ref)


@nki.jit
def _out_proj_published(ctx, out_absorb_w, o_proj_w, output_buffer=None, ctx_t_sbuf=None):
    """``mla_decode_out_proj`` with its private-HBM partial published to shared HBM."""
    partial = mla_decode_out_proj(
        ctx,
        out_absorb_w,
        o_proj_w,
        output_buffer=nl.private_hbm if output_buffer is None else output_buffer,
        ctx_t_sbuf=ctx_t_sbuf,
    )
    return publish_shared(partial)


@nki.jit
def _out_proj_sbuf_published(ctx, out_absorb_w, o_proj_w):
    """``mla_decode_out_proj`` as the attention layer calls it: the context already on chip, SBUF output."""
    ctx_t_sbuf = load_ctx_transposed(ctx, get_out_proj_shape(ctx, out_absorb_w, o_proj_w))
    partial = mla_decode_out_proj(
        (tuple(ctx.shape), ctx.dtype), out_absorb_w, o_proj_w, output_buffer=nl.sbuf, ctx_t_sbuf=ctx_t_sbuf
    )
    return publish_shared(partial)


def _out_proj_sbuf_ref(ctx, out_absorb_w, o_proj_w):
    return mla_decode_out_proj_torch_ref(ctx, out_absorb_w, o_proj_w)


out_proj_sbuf_ref = torch_ref_wrapper(_out_proj_sbuf_ref)


# fmt: off
OUT_PROJ_PARAM_NAMES = "tokens, n_heads, hidden_shard, dtype, sbuf_path"
OUT_PROJ_PARAMS = [
    # tokens, n_heads, hidden_shard, dtype, sbuf_path
    #
    # 1. The gigakernel's CP8 call: o_proj at TP16 gives 4 heads per rank over the 16 tokens of the
    #    block, each LNC2 program producing half of hidden, from a context already on chip into SBUF.
    (16, OPROJ_HEADS, GLM53_HIDDEN // 2, "bfloat16", True),
    # 2. The CP4 pair's call: the same, over 32 tokens.
    (32, OPROJ_HEADS, GLM53_HIDDEN // 2, "bfloat16", True),
    # 3. The HBM path at the CP8 shape, full hidden.
    (16, OPROJ_HEADS, GLM53_HIDDEN, "bfloat16", False),
    # 4. More heads per rank, which lengthens the accumulation over heads inside one PSUM bank.
    (8, HEADS, GLM53_HIDDEN, "bfloat16", False),
    # 5. One head, the degenerate case of o_proj's accumulation over heads.
    (8, 1, GLM53_HIDDEN, "bfloat16", False),
]
# fmt: on

OUT_PROJ_ALL_PARAMS = [pytest.param(*c, marks=pytest.mark.fast) for c in OUT_PROJ_PARAMS]


@pytest_test_metadata(name="GLM53 MLA Decode Output Projection")
@pytest_marks(["attention", "mla", "tkg", "glm53"])
class TestGlm53MlaDecodeOutProj:
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(OUT_PROJ_PARAM_NAMES, OUT_PROJ_ALL_PARAMS, abbrevs=ABBREVS)
    def test_mla_decode_out_proj(
        self,
        test_manager: Orchestrator,
        tokens: int,
        n_heads: int,
        hidden_shard: int,
        dtype,
        sbuf_path: bool,
        platform_target,
    ):
        """The W_UV absorb fused with this rank's rows of the output projection."""
        np.random.seed(42)
        np_dtype = np.dtype(dtype)

        def build(_config):
            return {
                "ctx": rand((tokens, n_heads, KV_LORA), np_dtype),
                # Latent-major, as the store lays it out: [C, heads, v].
                "out_absorb_w": rand((KV_LORA, n_heads, V_HEAD_DIM), np_dtype),
                # 1/sqrt(fan_in), so accumulating over n_heads * v_head_dim stays inside bf16's range
                # instead of measuring overflow.
                "o_proj_w": rand(
                    (n_heads * V_HEAD_DIM, hidden_shard),
                    np_dtype,
                    std=1.0 / np.sqrt(n_heads * V_HEAD_DIM),
                ),
            }

        def output_tensor_descriptor(ki):
            # A PARTIAL SUM over heads, not the layer output: only reducing across the head-sharded
            # ranks completes it. This validates exactly one rank's contribution.
            return {"attn_out": np.zeros((tokens, hidden_shard), dtype=ki["ctx"].dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_out_proj_sbuf_published if sbuf_path else _out_proj_published,
            torch_ref=out_proj_sbuf_ref if sbuf_path else out_proj_ref,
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
