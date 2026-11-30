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

import numpy as np
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_prologue.mtp_prologue import mtp_prologue
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_prologue.mtp_prologue_torch import mtp_prologue_torch_ref

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.mtp_prologue.test_mtp_prologue_utils import (
    build_mtp_prologue,
)
from test.utils.common_dataclasses import TKG_INFERENCE_ARGS, CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import (
    UnitTestFramework,
    torch_ref_wrapper,
)

# Torch reference
mtp_prologue_ref = torch_ref_wrapper(mtp_prologue_torch_ref)


def _run_mtp_prologue_test(
    test_manager: Orchestrator,
    tokens: int,
    hidden: int,
    zero_position: bool,
    shard_degree: int,
    shard_rank: int,
    platform_target: Platforms,
    rtol: float = 2e-2,
):
    """Common runner for the GLM5.3 MTP prologue tests (LNC=2)."""
    build_kw = {
        "tokens": tokens,
        "hidden": hidden,
        "zero_position": zero_position,
        "shard_degree": shard_degree,
        "shard_rank": shard_rank,
    }

    def output_tensor_descriptor(ki):
        # [T, H_out]: this rank's slice of the MTP block's hidden_states, in the input dtype.
        return {"out": np.zeros((tokens, hidden // shard_degree), dtype=ki["inputs_embeds"].dtype)}

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=mtp_prologue,
        torch_ref=mtp_prologue_ref,
        kernel_input_generator=lambda _: build_mtp_prologue(**build_kw),
        output_tensor_descriptor=output_tensor_descriptor,
    )
    compiler_args = CompilerArgs(
        logical_nc_config=2,
        platform_target=platform_target,
    )
    framework.run_test(
        test_config=None,
        compiler_args=compiler_args,
        rtol=rtol,
        atol=1e-5,
        inference_args=TKG_INFERENCE_ARGS,
    )


# =============================================================================
# GLM5.3 MTP-layer prologue tests
# =============================================================================

_ABBREVS = {
    "tokens": "t",
    "hidden": "hid",
    "zero_position": "pos0",
    "shard_degree": "n",
    "shard_rank": "r",
}

# fmt: off
MTP_PROLOGUE_PARAM_NAMES = "tokens, hidden, zero_position, shard_degree, shard_rank"
MTP_PROLOGUE_PARAMS = [
    # The MTP (speculative-decode draft) layer's prologue -- model layer 78 -- as one rank of the
    # gigakernel's 8-rank query group runs it. hidden = config.hidden_size = 6144, and the eh_proj
    # contraction is 2H = 12288. Every weight is bf16 because the checkpoint says so:
    # quantization_config.exclude lists all of model.layers.78.
    #
    # tokens: the rows the gigakernel projects. S at a later draft step (1 at CP8, 2 at the CP4
    #   pair), 8 S at MTP_0 (8 and 16).
    #
    # zero_position: a token at position 0 has no predecessor, so the reference masks its embedding
    # to zero. A decode replay never sees position 0, so the True arms are the ONLY thing that covers
    # the mask.
    #
    # shard_degree: N for the column shard of eh_proj, the 8-rank query group: a feature-axis
    #   AllGather is only defined across ranks holding the same token rows. H_out = 768 = 512 + 256,
    #   so each program's 384 columns end on a ragged output tile.
    # shard_rank: rank 0 is where a dropped column offset is invisible (its slice starts at 0), so
    #   the interesting ranks are the last and a middle one.
    # tokens, hidden, zero_position, shard_degree, shard_rank
    (1,  6144, False, 8, 0),
    (1,  6144, False, 8, 7),
    (2,  6144, True,  8, 3),
    (8,  6144, True,  8, 5),
    (16, 6144, False, 8, 7),
]
# fmt: on

MTP_PROLOGUE_ALL_PARAMS = [pytest.param(*c, marks=pytest.mark.fast) for c in MTP_PROLOGUE_PARAMS]
_NON_TRN2 = list(set(Platforms) - {Platforms.TRN2})

_BF16_ULP = 2.0**-7
"""Largest relative spacing of bfloat16: 8 mantissa bits, so a value just above a power of two has
its neighbour ``2**-7`` away in relative terms."""


@pytest_test_metadata(name="GLM53 MTP Prologue")
@pytest_marks(["mtp", "tkg", "glm53"])
class TestGlm53MtpPrologueKernel:
    @pytest.mark.platforms(exclude=_NON_TRN2)
    @pytest_parametrize(MTP_PROLOGUE_PARAM_NAMES, MTP_PROLOGUE_ALL_PARAMS, abbrevs=_ABBREVS)
    def test_mtp_prologue(
        self,
        test_manager: Orchestrator,
        tokens: int,
        hidden: int,
        zero_position: bool,
        shard_degree: int,
        shard_rank: int,
        platform_target,
    ):
        """GLM5.3 MTP prologue on one rank of the query group (see MTP_PROLOGUE_PARAMS)."""
        kwargs = {k: v for k, v in locals().items() if k != "self"}
        _run_mtp_prologue_test(**kwargs)

    @pytest.mark.parametrize("shard_rank", [0, 3, 5, 7])
    def test_column_shard_matches_the_replicated_slice(self, shard_rank: int):
        """
        A column shard must reproduce the replicated output's columns, to within one bf16 ULP.

        Host-side because it is about the contract: gathering concatenates, so if a column's value depended
        on which slice computed it, the gathered row would be something no unsharded run produces.

        Not bit-exact, and that is benign. The algebra commutes, but torch's sgemm blocks its fp32
        accumulation differently at N=768 than N=6144 (~1.4e-5 relative, measured), and the reference then
        rounds to bf16 to mirror the kernel's PSUM drain (``mtp_prologue_torch.py``). About one element
        in 1500 straddles a rounding tie. One ULP is still decisive: a wrong column offset or wrong-half
        read gives O(1) error, not 2**-7.
        """

        def _ref(**build_kw):
            # ml_dtypes.bfloat16 is what the builder emits and what torch.as_tensor refuses, so widen in
            # numpy first. The values are already bf16-exact, and the reference re-rounds them anyway.
            inputs = {
                key: (value.astype(np.float32) if hasattr(value, "dtype") and value.dtype.kind not in "iu" else value)
                for key, value in build_mtp_prologue(**build_kw).items()
            }
            return mtp_prologue_torch_ref(**inputs)["out"].float()

        degree = 8
        full = _ref(tokens=2, hidden=6144)
        shard = _ref(tokens=2, hidden=6144, shard_degree=degree, shard_rank=shard_rank)

        width = 6144 // degree
        expected = full[:, shard_rank * width : (shard_rank + 1) * width]
        assert shard.shape == expected.shape, f"{shard.shape} != {expected.shape}"

        diff = (shard - expected).abs()
        within_one_ulp = diff <= _BF16_ULP * expected.abs().clamp_min(2.0**-126)
        assert within_one_ulp.all(), (
            f"rank {shard_rank}: {int((~within_one_ulp).sum())} columns differ by MORE than one bf16 ULP; "
            f"max relative {(diff / expected.abs().clamp_min(2.0**-126)).max().item():.3e}"
        )
        # A wrong offset would move nearly every column, so cap the tie-straddles well below that.
        differing = int((shard != expected).sum())
        assert differing <= shard.numel() // 100, f"rank {shard_rank}: {differing}/{shard.numel()} columns differ"
