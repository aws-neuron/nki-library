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
"""``indexer_residency_mask`` against its host twin, at the shapes the decode gigakernel builds it."""

import numpy as np
import pytest
import torch
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_residency_mask import (
    indexer_residency_mask,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_torch import (
    indexer_residency_mask_np,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.test_indexer_utils import (
    ABBREVS,
    KEYS_LOCAL,
    TOKENS,
)
from test.utils.common_dataclasses import TKG_INFERENCE_ARGS, CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper


def indexer_residency_mask_torch_ref(positions, num_keys, num_tokens, key_base, mask_out=None):  # noqa: ARG001
    """The host twin at the kernel's signature."""
    mask = indexer_residency_mask_np(np.asarray(positions).reshape(-1), key_base, num_keys, num_tokens)
    return {"mask_add": torch.from_numpy(mask)}


_mask_ref = torch_ref_wrapper(indexer_residency_mask_torch_ref)

# fmt: off
MASK_PARAM_NAMES = "tokens, num_keys, key_base, base_position"
MASK_PARAMS = [
    # tokens, num_keys, key_base, base_position
    # The step's base inside this rank's slice: the slice splits into kept and dropped keys.
    (TOKENS, KEYS_LOCAL, 0, 12345),
    # The slice entirely below the base (all kept) and entirely at or above it (all dropped).
    (TOKENS, KEYS_LOCAL, 0, KEYS_LOCAL),
    (TOKENS, KEYS_LOCAL, KEYS_LOCAL, 1000),
    # A slice starting past 0, as on a non-zero rank of the key group, with the base on a tile edge.
    (TOKENS, 4096, 8192, 8192 + 2 * 128),
    # One token row, the degenerate width.
    (1, 1024, 0, 513),
]
# fmt: on

MASK_ALL_PARAMS = [pytest.param(*c, marks=pytest.mark.fast) for c in MASK_PARAMS]


@pytest_test_metadata(name="GLM53 DSA Indexer Residency Mask")
@pytest_marks(["attention", "indexer", "dsa", "tkg", "glm53"])
class TestGlm53IndexerResidencyMask:
    @pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
    @pytest_parametrize(MASK_PARAM_NAMES, MASK_ALL_PARAMS, abbrevs=ABBREVS)
    def test_indexer_residency_mask(
        self,
        test_manager: Orchestrator,
        tokens: int,
        num_keys: int,
        key_base: int,
        base_position: int,
        platform_target: Platforms,
    ):
        """0.0 for a key below the step's base position, -MASK_BOUND at or above it, repeated per token."""

        def build(_config):
            positions = np.arange(base_position, base_position + tokens, dtype=np.int32)
            return {"positions": positions, "num_keys": num_keys, "num_tokens": tokens, "key_base": key_base}

        def output_tensor_descriptor(_ki):
            return {"mask_add": np.zeros((128, (num_keys // 128) * tokens), dtype=np.float32)}

        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=indexer_residency_mask,
            torch_ref=_mask_ref,
            kernel_input_generator=build,
            output_tensor_descriptor=output_tensor_descriptor,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
            rtol=0,
            atol=0,
            inference_args=TKG_INFERENCE_ARGS,
        )
