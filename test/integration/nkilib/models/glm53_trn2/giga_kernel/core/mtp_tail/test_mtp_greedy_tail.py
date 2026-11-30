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

"""GLM5.3 MTP greedy sampling tail: norm + lm_head + global argmax, collectives included."""

import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_tail.mtp_greedy_tail import glm53_mtp_greedy_tail
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_tail.mtp_greedy_tail_torch import (
    glm53_mtp_greedy_tail_torch_ref,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.mtp_tail.test_mtp_greedy_tail_utils import (
    MtpTailConfig,
    build_mtp_tail_inputs,
)
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework

PARAM_NAMES = "collective_ranks, tokens, vocab, tie, emit_logits"
# fmt: off
PARAMS = [
    # The vocab-parallel head the gigakernel runs for each draft step and for the verify pass, over one
    # 64-rank vocab group per node. tokens is the group's gathered rows: 64 at CP8 (one per rank), 128
    # at the CP4 pair (two per rank).
    #
    # ranks: VTP. 64 is the gigakernel's (V_s = 154880 / 64 = 2420, 1210 a program); 16 is the same
    #        kernel scaled down.
    # vocab: 154880 is GLM5.3's. 8192 makes the fast arms cheap: at V_s = 512 each program's 256 columns
    #        fit one PSUM tile, the single-vocab-chunk path the production shard tiles.
    # tie:   give every rank the SAME shard so all shards' maxima are bit-identical. Then the winner is
    #        decided ONLY by the lowest-global-index rule, which random shards never exercise.
    # emit_logits: also gate the [T, V_s] logit shard, which tells a wrong logit from a wrong reduce.
    # ranks, tokens, vocab, tie, emit_logits
    pytest.param(16,  32,   8192, False, False, marks=pytest.mark.fast),
    pytest.param(16,  32,   8192, True,  False, marks=pytest.mark.fast),
    pytest.param(16,  32,   8192, False, True,  marks=pytest.mark.fast),
    pytest.param(64,  64, 154880, False, False),
    pytest.param(64, 128, 154880, False, False),
    pytest.param(64,  64, 154880, False, True),
]
# fmt: on
_ABBREVS = {"collective_ranks": "ranks", "tokens": "t", "vocab": "v", "tie": "tie", "emit_logits": "logits"}
_NON_TRN2 = list(set(Platforms) - {Platforms.TRN2})


@pytest_test_metadata(name="GLM53 MTP greedy sampling tail - collectives")
@pytest_marks(["collectives", "mtp", "tkg", "glm53"])
@pytest.mark.high_rank
@pytest.mark.platforms(exclude=_NON_TRN2)
class TestGlm53MtpGreedyTail:
    """The head: RMSNorm, the vocab-sharded lm_head, and the global argmax over the vocab group (LNC=2)."""

    @pytest_parametrize(PARAM_NAMES, PARAMS, abbrevs=_ABBREVS)
    def test_mtp_greedy_tail(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        collective_ranks: int,
        tokens: int,
        vocab: int,
        tie: bool,
        emit_logits: bool,
    ):
        cfg = MtpTailConfig(ranks=collective_ranks, tokens=tokens, vocab=vocab, tie=tie, emit_logits=emit_logits)

        def create_inputs(rank_id: int):
            return build_mtp_tail_inputs(cfg, rank_id)

        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_mtp_greedy_tail,
            torch_ref=glm53_mtp_greedy_tail_torch_ref,
            per_rank_input_generator=create_inputs,
            collective_ranks=collective_ranks,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=["logits", "tokens"] if emit_logits else ["tokens"],
            # The logits are one bf16 GEMM over H = 6144 accumulated in fp32. Tokens are uint32 ids, so
            # the same comparison is an EXACT match for them -- any difference is >= 1.
            rtol=2e-2,
            atol=1e-5,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-x"])
