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
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_q_proj import indexer_q_proj
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_torch import (
    indexer_q_proj_torch_ref,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.test_indexer_utils import (
    ABBREVS,
    INDEX_HEAD_DIM,
    INDEX_N_HEADS,
    KEY_SHARD,
    Q_LORA,
    TOKENS,
    rand,
)
from test.utils.common_dataclasses import TKG_INFERENCE_ARGS, CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

q_proj_ref = torch_ref_wrapper(indexer_q_proj_torch_ref)


@nki.jit
def _indexer_q_proj_published(q_resid: nl.NkiTensor, wq_b: nl.NkiTensor) -> nl.NkiTensor:
    """``indexer_q_proj`` with its private-HBM shard copied to a kernel output, which must be shared HBM."""
    q_private = indexer_q_proj(q_resid=q_resid, wq_b=wq_b)
    q_out = nl.ndarray(q_private.shape, dtype=q_private.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=q_out, src=q_private)
    return q_out


_Q_FULL = INDEX_N_HEADS * INDEX_HEAD_DIM  # 4096

# fmt: off
Q_PROJ_PARAM_NAMES = "tokens, q_shard, dtype"
Q_PROJ_PARAMS = [
    # tokens, q_shard, dtype
    #
    # 1. The production shape: 4096 column-sharded over the key group of 8, so 512 per rank. Those are the
    #    only ranks sharing this sequence's query tokens, hence the only ones that can gather for it.
    (TOKENS, _Q_FULL // KEY_SHARD, "bfloat16"),
    # 2. A 64-way column shard, the finer variant that pairs with an all-to-all instead of a gather.
    #    64 columns is half a head, which is fine precisely because RoPE is deferred past the gather.
    (TOKENS, _Q_FULL // 64, "bfloat16"),
    # 3. UNSHARDED control. The full 4096 needs exactly 8 PSUM banks, so this is also the boundary case
    #    of the bank assert -- one wider and the kernel must reject it.
    (TOKENS, _Q_FULL, "bfloat16"),
    # 4. One token.
    (1, _Q_FULL // KEY_SHARD, "bfloat16"),
]
# fmt: on

Q_PROJ_ALL_PARAMS = [pytest.param(*c, marks=pytest.mark.fast) for c in Q_PROJ_PARAMS]


@pytest_test_metadata(name="GLM53 DSA Indexer Query Projection")
@pytest_marks(["attention", "indexer", "dsa", "tkg", "glm53"])
class TestGlm53IndexerQProj:
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(Q_PROJ_PARAM_NAMES, Q_PROJ_ALL_PARAMS, abbrevs=ABBREVS)
    def test_indexer_q_proj(
        self,
        test_manager: Orchestrator,
        tokens: int,
        q_shard: int,
        dtype,
        platform_target,
    ):
        """The column-sharded indexer query up-projection (see Q_PROJ_PARAMS)."""
        np.random.seed(42)
        np_dtype = np.dtype(dtype)

        def build(_config):
            return {
                # The COMPLETE latent: this is the MLA path's already-gathered q_lora, reused as-is.
                "q_resid": rand((tokens, Q_LORA), np_dtype),
                "wq_b": rand((Q_LORA, q_shard), np_dtype),
            }

        def output_tensor_descriptor(ki):
            return {"q_shard": np.zeros((tokens, q_shard), dtype=ki["q_resid"].dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_indexer_q_proj_published,
            torch_ref=q_proj_ref,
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


@pytest_marks(["attention", "indexer", "dsa", "tkg", "glm53"])
class TestGlm53IndexerQProjPaddingRows:
    """Row 0 real, every other token row ZERO -- the shape decode actually runs.

    Only one slot per sequence carries a token; the other ``spec - 1`` are padding whose query latent is
    zero. ``indexer_q_proj`` stages ``q_resid`` into a tile allocated at the full 128 partitions but writes
    only ``T`` rows, then transposes the WHOLE tile, so a real row's result must not depend on what the
    other rows hold. Measured at 128 ranks with true positions, changing nothing but the padding: zero
    padding gives the real token 1023 of its correct 2048 keys, filled padding gives 2028; and the score
    kernel and both top-k stages were each shown clean under the same all-zero rows.
    """

    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(
        Q_PROJ_PARAM_NAMES,
        [
            pytest.param(TOKENS, _Q_FULL // KEY_SHARD, "bfloat16", marks=pytest.mark.fast),
            pytest.param(8, _Q_FULL // KEY_SHARD, "bfloat16", marks=pytest.mark.fast),
            pytest.param(8, _Q_FULL, "bfloat16", marks=pytest.mark.fast),
        ],
        abbrevs=ABBREVS,
    )
    def test_q_proj_padding_rows(self, test_manager: Orchestrator, tokens: int, q_shard: int, dtype, platform_target):
        np.random.seed(42)
        np_dtype = np.dtype(dtype)

        def build(_config):
            qr = rand((tokens, Q_LORA), np_dtype)
            qr[1:] = 0
            return {"q_resid": qr, "wq_b": rand((Q_LORA, q_shard), np_dtype)}

        def output_tensor_descriptor(ki):
            return {"q_shard": np.zeros((tokens, q_shard), dtype=ki["q_resid"].dtype)}

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_indexer_q_proj_published,
            torch_ref=q_proj_ref,
            kernel_input_generator=build,
            output_tensor_descriptor=output_tensor_descriptor,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
            rtol=3e-2,
            atol=1e-2,
            inference_args=TKG_INFERENCE_ARGS,
        )
