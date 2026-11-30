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

"""GLM5.3 vocab-sharded embedding gather: zero-or-row lookup + all_reduce, collectives included."""

import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_embed.mtp_embed_gather import glm53_mtp_embed_gather
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_embed.mtp_embed_gather_torch import (
    glm53_mtp_embed_gather_torch_ref,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.mtp_embed.test_mtp_embed_gather_utils import (
    MtpEmbedConfig,
    build_mtp_embed_inputs,
)
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework

PARAM_NAMES = "ranks, rows, id_case"
# fmt: off
PARAMS = [
    # The MTP embedding lookup, vocab-parallel over the gigakernel's 8-rank query group.
    #
    # ranks: W. 8 is the gigakernel's (V_s = 154880/8 = 19360). 16 is the same kernel at a wider
    #        group, which moves every shard boundary -- so the two together catch an ownership test
    #        that only happens to work at one V_s.
    # rows:  T. The gigakernel embeds S rows at a later draft step (1 at CP8, 2 at the CP4 pair) and
    #        8 S at MTP_0 and the verify entry (8 and 16). 8 and 16 are the arms where the per-row
    #        mask differs WITHIN a call; 8 takes the PE sum and 16 the column-gather sum.
    # id_case: see _token_ids. `oob` is the arm that proves the memset, `first_last` the arm that
    #        proves vocab_base is read at all (rank 0's base is 0, so it hides the bug).
    # ranks, rows, id_case
    pytest.param(8,  1, "spread",     marks=pytest.mark.fast),
    pytest.param(8,  1, "boundary",   marks=pytest.mark.fast),
    pytest.param(8,  1, "first_last", marks=pytest.mark.fast),
    pytest.param(8,  1, "oob",        marks=pytest.mark.fast),
    pytest.param(8,  2, "spread",     marks=pytest.mark.fast),
    pytest.param(8,  8, "boundary",   marks=pytest.mark.fast),
    pytest.param(8, 16, "spread"),
    pytest.param(16, 1, "first_last"),
]
# fmt: on
_NON_TRN2 = list(set(Platforms) - {Platforms.TRN2})
_ABBREVS = {"ranks": "w", "rows": "t", "id_case": "ids"}


@pytest_test_metadata(name="GLM53 MTP vocab-sharded embedding gather - collectives")
@pytest_marks(["collectives", "mtp", "tkg", "glm53"])
@pytest.mark.high_rank
@pytest.mark.platforms(exclude=_NON_TRN2)
class TestGlm53MtpEmbedGather:
    """The MTP embedding: zero-or-row lookup plus an SBUF AllGather and on-chip sum (LNC=2)."""

    @pytest_parametrize(PARAM_NAMES, PARAMS, abbrevs=_ABBREVS)
    def test_mtp_embed_gather(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        ranks: int,
        rows: int,
        id_case: str,
    ):
        cfg = MtpEmbedConfig(ranks=ranks, rows=rows, id_case=id_case)

        def create_inputs(rank_id: int):
            return build_mtp_embed_inputs(cfg, rank_id)

        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_mtp_embed_gather,
            torch_ref=glm53_mtp_embed_gather_torch_ref,
            per_rank_input_generator=create_inputs,
            collective_ranks=ranks,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=["out"],
            # EXACT. Nothing here is contracted or averaged: exactly one rank contributes a row and
            # the rest contribute exact zeros, so x + 0 is bit-preserving and the reduced result
            # equals the table row byte for byte. A tolerance would hide a wrong-row bug whenever
            # the wrong row happened to be numerically close.
            rtol=0.0,
            atol=0.0,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-x"])
