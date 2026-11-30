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

"""GLM5.3 MTP draft prologue composition: embed reduce + sharded eh_proj + column AllGather."""

import pytest
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_block import (
    glm53_mtp_draft_prologue_trn2_kernel,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_block_torch import (
    glm53_mtp_draft_prologue_trn2_torch_ref,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.test_mtp_block_utils import (
    MtpDraftPrologueConfig,
    build_mtp_draft_prologue_inputs,
)
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework

PARAM_NAMES = "ranks, rows, id_case, zero_position"
# fmt: off
PARAMS = [
    # ranks is 8 everywhere: N and W are the gigakernel's 8-rank query group, the widest group whose
    # ranks share their token rows. There is no wider arm to write.
    #
    # rows: S at a later draft step (1 at CP8, 2 at the CP4 pair), 8 S at MTP_0 (8 and 16).
    #
    # ranks, rows, id_case, zero_position
    pytest.param(8, 1,  "spread",   False, marks=pytest.mark.fast),
    # T > 1 catches a gather working by accident: at T = 1 the gathered [8, 768] is already the wanted
    # [1, 6144] under a bare reshape. At T > 1 collective_dim=1 has to be real.
    pytest.param(8, 2,  "spread",   False, marks=pytest.mark.fast),
    pytest.param(8, 8,  "spread",   True,  marks=pytest.mark.fast),
    pytest.param(8, 16, "boundary", False),
    pytest.param(8, 1, "boundary", False, marks=pytest.mark.fast),  # first/last id of every slice
    pytest.param(8, 1, "oob",      False, marks=pytest.mark.fast),  # nobody owns it -> zero embedding
    pytest.param(8, 1, "spread",   True,  marks=pytest.mark.fast),  # positions == 0 mask
]
# fmt: on
_ABBREVS = {"ranks": "n", "rows": "t", "id_case": "ids", "zero_position": "pos0"}
_NON_TRN2 = list(set(Platforms) - {Platforms.TRN2})


@pytest_test_metadata(name="GLM53 MTP draft prologue composition - collectives")
@pytest_marks(["collectives", "mtp", "tkg", "glm53"])
@pytest.mark.high_rank
@pytest.mark.skip_simulation
@pytest.mark.platforms(exclude=_NON_TRN2)
class TestGlm53MtpDraftPrologue:
    """One draft step's input path: two collectives and two core kernels, composed (LNC=2)."""

    @pytest_parametrize(PARAM_NAMES, PARAMS, abbrevs=_ABBREVS)
    def test_mtp_draft_prologue(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        ranks: int,
        rows: int,
        id_case: str,
        zero_position: bool,
    ):
        cfg = MtpDraftPrologueConfig(ranks=ranks, rows=rows, id_case=id_case, zero_position=zero_position)

        def create_inputs(rank_id: int):
            return build_mtp_draft_prologue_inputs(cfg, rank_id)

        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_mtp_draft_prologue_trn2_kernel,
            torch_ref=glm53_mtp_draft_prologue_trn2_torch_ref,
            per_rank_input_generator=create_inputs,
            collective_ranks=ranks,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=["out"],
            # The embedding reduce is exact, so the whole budget belongs to the 12288-long bf16
            # eh_proj contraction -- the same tolerance the standalone prologue arms use.
            rtol=2e-2,
            atol=1e-5,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-x"])
