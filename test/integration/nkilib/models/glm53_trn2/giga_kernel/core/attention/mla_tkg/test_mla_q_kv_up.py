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
import numpy as np
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_q_kv_up import mla_decode_q_kv_up
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_proj_torch import (
    mla_decode_q_kv_up_torch_ref,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.test_mla_proj_utils import (
    ABBREVS,
    HEADS,
    KV_LORA,
    KV_ROW,
    P_MAX,
    Q_LORA,
    QK_NOPE,
    QK_ROPE,
    TOKENS,
    rand,
    rope_tables,
)
from test.integration.nkilib.models.glm53_trn2.giga_kernel.kernel_test_utils import publish_shared
from test.utils.common_dataclasses import TKG_INFERENCE_ARGS, CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

q_kv_up_ref = torch_ref_wrapper(mla_decode_q_kv_up_torch_ref)


@nki.jit
def q_kv_up_published(
    q_latent,
    kv_row,
    q_norm_w,
    kv_norm_w,
    wq_b,
    q_absorb_w,
    cos,
    sin,
    num_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    norm_eps: float = 1e-6,
    query_in_sbuf: bool = False,
):
    """``mla_decode_q_kv_up`` with its private-HBM outputs published to shared HBM."""
    q_absorbed, q_pe, kv_row_new, q_latent_normed = mla_decode_q_kv_up(
        q_latent,
        kv_row,
        q_norm_w,
        kv_norm_w,
        wq_b,
        q_absorb_w,
        cos,
        sin,
        num_heads,
        qk_nope_head_dim,
        qk_rope_head_dim,
        kv_lora_rank,
        norm_eps=norm_eps,
        query_in_sbuf=query_in_sbuf,
    )
    return (
        publish_shared(q_absorbed),
        publish_shared(q_pe),
        publish_shared(kv_row_new),
        publish_shared(q_latent_normed),
    )


# fmt: off
Q_KV_UP_PARAM_NAMES = "tokens, n_heads, dtype, query_in_sbuf"
Q_KV_UP_PARAMS = [
    # tokens, n_heads, dtype, query_in_sbuf
    #
    # 1. The gigakernel's call: the token group's 8 rows, this rank's 8 heads, the query left in SBUF
    #    for the head gather.
    (TOKENS, HEADS, "bfloat16", True),
    # 2. The same with the query published to HBM.
    (TOKENS, HEADS, "bfloat16", False),
    # 3. One head, which is what the per-head absorb and transpose loop degenerates to.
    (TOKENS, 1, "bfloat16", False),
    # 4. One token. Both RMSNorms reduce along the free axis, so a single partition exercises them
    #    without any cross-partition help.
    (1, HEADS, "bfloat16", False),
    # 5. All 64 heads unsharded: four 16-head absorb weight chunks.
    (8, 64, "bfloat16", True),
]
# fmt: on

Q_KV_UP_ALL_PARAMS = [pytest.param(*c, marks=pytest.mark.fast) for c in Q_KV_UP_PARAMS]


@pytest_test_metadata(name="GLM53 MLA Decode Q-KV Up Projection")
@pytest_marks(["attention", "mla", "tkg", "glm53"])
class TestGlm53MlaDecodeQKvUp:
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(Q_KV_UP_PARAM_NAMES, Q_KV_UP_ALL_PARAMS, abbrevs=ABBREVS)
    def test_mla_decode_q_kv_up(
        self,
        test_manager: Orchestrator,
        tokens: int,
        n_heads: int,
        dtype,
        query_in_sbuf: bool,
        platform_target,
    ):
        """Norms, query up-projection, RoPE and the W_UK absorb, all post-AllGather."""
        np.random.seed(42)
        np_dtype = np.dtype(dtype)
        qk_head_dim = QK_NOPE + QK_ROPE

        def build(_config):
            cos, sin = rope_tables(tokens, QK_ROPE)
            return {
                # Both latents are COMPLETE here, i.e. post-AllGather. The kernel asserts the widths,
                # so a forgotten AllGather fails loudly instead of silently scaling the norm.
                "q_latent": rand((tokens, Q_LORA), np_dtype),
                "kv_row": rand((tokens, KV_ROW), np_dtype),
                "q_norm_w": rand((1, Q_LORA), np.float32, std=0.1) + 1.0,
                "kv_norm_w": rand((1, KV_LORA), np.float32, std=0.1) + 1.0,
                # HEAD-sharded: this rank's heads only, which is why no collective follows it.
                "wq_b": rand((Q_LORA, n_heads * qk_head_dim), np_dtype),
                "q_absorb_w": rand((n_heads, QK_NOPE, KV_LORA), np_dtype),
                "cos": cos,
                "sin": sin,
                "num_heads": n_heads,
                "qk_nope_head_dim": QK_NOPE,
                "qk_rope_head_dim": QK_ROPE,
                "kv_lora_rank": KV_LORA,
                "query_in_sbuf": query_in_sbuf,
            }

        def output_tensor_descriptor(ki):
            # Order must match the kernel's return tuple. The two query tiles are TILED feature-major
            # -- feature c at [c % P_MAX, c // P_MAX] -- which is the attention core's input contract.
            io_dtype = ki["q_latent"].dtype
            return {
                "q_absorbed": np.zeros((P_MAX, KV_LORA // P_MAX, tokens, n_heads), dtype=io_dtype),
                "q_pe": np.zeros((P_MAX, tokens, n_heads), dtype=io_dtype),
                "kv_row_new": np.zeros((tokens, KV_ROW), dtype=io_dtype),
                # Published for the DSA indexer; the down-projection's latent is un-normalized and so
                # is not a substitute for it.
                "q_latent_normed": np.zeros((tokens, Q_LORA), dtype=io_dtype),
            }

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=q_kv_up_published,
            torch_ref=q_kv_up_ref,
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
