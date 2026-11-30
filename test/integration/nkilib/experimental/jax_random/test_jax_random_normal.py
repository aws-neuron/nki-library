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

"""Device tests of random_normal_dynamic_partitionable against its torch reference and pinned XLA:CPU values:
float32 and bfloat16, two keys, LNC=1 and LNC=2 (one, odd and several row blocks), several tiles and buffer depths,
more than 2**32 elements, shards, and rejected calls."""

from typing import final

import numpy as np
import pytest
from nkilib.core.utils.torch_ref_wrapper import torch_ref_wrapper
from nkilib.experimental.jax_random.jax_random_normal import (
    normal_generation_2d,
    random_normal_dynamic_partitionable,
)
from nkilib.experimental.jax_random.jax_random_normal_torch import (
    BF16,
    random_normal_dynamic_partitionable_torch_ref,
)

from test.integration.nkilib.experimental.jax_random.jax_random_normal_ref import (
    FULL_COMPARE_MAX,
    make_comparator,
    make_sampled_validation_args,
)
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework

KEYS = {"k42": (0, 42), "kdead": (0xDEADBEEF, 0x12345678)}
# neuron-explorer fails on the hardware profiles of outputs past 2**32 elements (an int32 index overflows in
# kelf/mem_util.go), so a case past 2**31 elements runs and is validated without a profile capture.
PROFILED_ELEMENTS_MAX = 1 << 31


@pytest.fixture
def hw_profile_enabled(hw_profile_enabled: bool, perf_analysis_enabled: bool, request: pytest.FixtureRequest) -> bool:
    """The session's hardware-profile setting, off for an output of more than ``PROFILED_ELEMENTS_MAX`` elements.
    Such a case is skipped when the session analyses or uploads profiles, which need the capture."""
    params = request.node.callspec.params if hasattr(request.node, "callspec") else {}
    if params.get("n_rows", 0) * params.get("n_cols", 0) <= PROFILED_ELEMENTS_MAX:
        return hw_profile_enabled
    if hw_profile_enabled and (perf_analysis_enabled or request.config.getoption("upload_profile_to_explorer", None)):
        pytest.skip(f"no profile is captured for an output past {PROFILED_ELEMENTS_MAX} elements")
    return False


def run_normal_test(
    test_manager: Orchestrator,
    platform_target: Platforms,
    key_name: str,
    n_rows: int,
    n_cols: int,
    tile_cols: int,
    buffer_degree: int,
    dtype: str,
    lnc: int = 1,
    is_negative_test: bool = False,
    offset: int | None = None,
    row_stride: int | None = None,
) -> None:
    key = KEYS[key_name]
    out_np = BF16 if dtype == "bfloat16" else np.float32

    def input_generator(test_config):
        inputs = {
            "key": np.array(key, dtype=np.uint32),
            "n_rows": n_rows,
            "n_cols": n_cols,
            "tile_cols": tile_cols,
            "buffer_degree": buffer_degree,
            "dtype": dtype,
        }
        if offset is not None:
            inputs["offset"] = np.array([offset >> 32, offset & 0xFFFFFFFF], dtype=np.uint32)
        if row_stride is not None:
            inputs["row_stride"] = row_stride
        return inputs

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=random_normal_dynamic_partitionable,
        torch_ref=torch_ref_wrapper(random_normal_dynamic_partitionable_torch_ref),
        kernel_input_generator=input_generator,
        output_tensor_descriptor=lambda _: {"out": np.zeros((n_rows, n_cols), dtype=out_np)},
    )
    check = {
        "key": key,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "dtype": dtype,
        "offset": offset or 0,
        "row_stride": row_stride,
    }
    sampled = not is_negative_test and n_rows * n_cols > FULL_COMPARE_MAX
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
        is_negative_test=is_negative_test,
        custom_comparator=None if is_negative_test or sampled else make_comparator(**check),
        custom_validation_args=make_sampled_validation_args(**check) if sampled else None,
    )


def _fast(*case, reason: str | None = None):
    marks = [pytest.mark.fast] + ([pytest.mark.keep_fast(reason=reason)] if reason else [])
    return pytest.param(*case, marks=marks)


PARAMS = "key_name, n_rows, n_cols, tile_cols, buffer_degree, dtype, lnc"
# fmt: off
CASES = [
    ("k42", 128, 128, 128, 1, "float32", 1),              # one row block, one tile
    _fast("kdead", 128, 128, 128, 1, "bfloat16", 2),      # one row block at LNC=2: the second program repeats it
    # Three row blocks at LNC=2, two column blocks.
    _fast("kdead", 384, 2048, 1024, 1, "float32", 2,
          reason="the only fast case with a padding slot after a real row block, so the only one that checks that "
                 "the counter stops advancing past the last row block"),
    # Clamped to the one column block.
    _fast("k42", 128, 128, 128, 4, "float32", 1, reason="the only case with buffer_degree above the column blocks"),
    ("k42", 256, 1024, 512, 2, "bfloat16", 2),            # two column blocks, two working sets
    ("kdead", 1152, 8192, 4096, 1, "float32", 2),         # nine row blocks at LNC=2
    ("kdead", 1152, 8192, 4096, 1, "bfloat16", 1),
    ("k42", 8192, 8192, 4096, 1, "float32", 2),           # jax.random.normal(key, (8192, 8192)), sampled rows
    ("k42", 8192, 8192, 4096, 1, "bfloat16", 2),
    ("k42", 8192, 8192, 4096, 1, "float32", 1),
    ("k42", 8192, 8192, 1024, 2, "float32", 1),           # narrower tiles, two working sets
    ("kdead", 32768, 8192, 4096, 1, "bfloat16", 2),       # 2**28 elements
    # Past 2**32 elements: the whole-tensor path whose counter high word changes between row blocks.
    ("kdead", 524416, 8192, 4096, 1, "bfloat16", 2),      # 2**32 + 2**20 elements
]
# Shards: a block of a full tensor, element (r, c) at offset + r * row_stride + c.
SHARD_PARAMS = "key_name, n_rows, n_cols, tile_cols, dtype, lnc, offset, row_stride"
SHARD_CASES = [
    # Third of four column shards of (256, 1536).
    _fast("k42", 256, 384, 128, "float32", 2, 768, 1536,
          reason="the only fast case with a width that is not a power of two, which only the shard path takes"),
    _fast("kdead", 256, 512, 256, "bfloat16", 2, 256 * 1024 + 512, 1024),  # block (1, 1) of a 2 x 2 grid
    # Rows cross 2**32.
    _fast("kdead", 256, 1024, 512, "float32", 1, (1 << 32) - 300, 1024,
          reason="the only fast case where a tile's low counter words carry into the high word"),
    # First of three column shards of (256, 3072).
    _fast("kdead", 256, 1024, 512, "float32", 1, None, 3072, reason="the only case with row_stride and no offset"),
    # Just below 2**33.
    _fast("k42", 128, 1024, 1024, "float32", 1, (1 << 33) - 128 * 1024, None,
          reason="the only case whose counters all have high word 1, past what the low-word checks cover"),
    ("k42", 128, 1024, 512, "float32", 2, 3 * 128 * 1024, None),      # fourth row shard at LNC=2: one row block
    ("kdead", 384, 1024, 512, "float32", 2, 1000, 2048),              # three row blocks of a shard at LNC=2
    ("k42", 256, 1024, 512, "bfloat16", 2, (1 << 32) - 300, None),    # rows cross 2**32 in bfloat16
    ("k42", 3072, 3072, 1024, "bfloat16", 2, 2 * 3072, 12288),  # third of four column shards of (3072, 12288)
    ("k42", 3072, 3072, 3072, "bfloat16", 1, 2 * 3072, 12288),  # the same with one tile per row block
    ("kdead", 8192, 4096, 4096, "float32", 2, 7 * 4096, 32768),  # last of eight column shards of (8192, 32768)
]
# (n_rows, n_cols, tile_cols, buffer_degree, dtype): calls the kernel rejects.
REJECTED = [
    _fast(128, 1024, 512, 1, "float16"),     # unsupported dtype
    _fast(128, 1 << 25, 4096, 1, "float32"),  # wider than the counter's column field
    (100, 1024, 512, 1, "float32"),          # rows not a multiple of 128
    _fast(0, 1024, 512, 1, "float32"),       # no rows
    _fast(128, 1536, 512, 1, "float32"),     # columns not a power of two
    _fast(128, 8192, 8192, 1, "float32"),    # working set over the SBUF limit
]
# fmt: on


@pytest_test_metadata(name="JaxRandomNormal", pytest_marks=["random", "rng"])
@final
class TestJaxRandomNormal:
    """random_normal_dynamic_partitionable against its torch reference and pinned XLA:CPU values."""

    @pytest.mark.parametrize(PARAMS, CASES)
    def test_jax_random_normal(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        key_name: str,
        n_rows: int,
        n_cols: int,
        tile_cols: int,
        buffer_degree: int,
        dtype: str,
        lnc: int,
    ) -> None:
        run_normal_test(
            test_manager=test_manager,
            platform_target=platform_target,
            key_name=key_name,
            n_rows=n_rows,
            n_cols=n_cols,
            tile_cols=tile_cols,
            buffer_degree=buffer_degree,
            dtype=dtype,
            lnc=lnc,
        )

    @pytest.mark.parametrize(SHARD_PARAMS, SHARD_CASES)
    def test_jax_random_normal_shard(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        key_name: str,
        n_rows: int,
        n_cols: int,
        tile_cols: int,
        dtype: str,
        lnc: int,
        offset: int | None,
        row_stride: int | None,
    ) -> None:
        run_normal_test(
            test_manager=test_manager,
            platform_target=platform_target,
            key_name=key_name,
            n_rows=n_rows,
            n_cols=n_cols,
            tile_cols=tile_cols,
            buffer_degree=1,
            dtype=dtype,
            lnc=lnc,
            offset=offset,
            row_stride=row_stride,
        )

    @pytest.mark.fast
    def test_jax_random_normal_shard_rejected(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """A row stride shorter than the block's rows."""
        run_normal_test(
            test_manager=test_manager,
            platform_target=platform_target,
            key_name="k42",
            n_rows=128,
            n_cols=1024,
            tile_cols=512,
            buffer_degree=1,
            dtype="float32",
            lnc=1,
            is_negative_test=True,
            offset=0,
            row_stride=512,
        )

    @pytest.mark.parametrize("n_rows, n_cols, tile_cols, buffer_degree, dtype", REJECTED)
    def test_jax_random_normal_rejected(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        n_rows: int,
        n_cols: int,
        tile_cols: int,
        buffer_degree: int,
        dtype: str,
    ) -> None:
        run_normal_test(
            test_manager=test_manager,
            platform_target=platform_target,
            key_name="k42",
            n_rows=n_rows,
            n_cols=n_cols,
            tile_cols=tile_cols,
            buffer_degree=buffer_degree,
            dtype=dtype,
            is_negative_test=True,
        )


@final
class TestNormalGeneration2d:
    """The generation normal_generation_2d plans for an N-D shape: its first prod(shape) elements are the output."""

    # fmt: off
    @pytest.mark.parametrize("shape, expected", [
        ((8192, 8192), (8192, 8192, 4096)),
        ((3072, 4, 8, 128), (1536, 8192, 4096)),
        ((3072, 256), (128, 8192, 4096)),        # padded to one row block
        ((24, 128, 3072), (1152, 8192, 4096)),
        ((3, 5, 7), (128, 128, 128)),            # padded; the tile shrinks to 128
        _fast(128, (128, 128, 128)),
    ])
    # fmt: on
    def test_normal_generation_2d(self, shape, expected) -> None:
        n_rows, n_cols, tile_cols = normal_generation_2d(shape)
        assert (n_rows, n_cols, tile_cols) == expected
        total = int(np.prod(shape))
        assert n_rows * n_cols >= total and n_rows % 128 == 0 and n_cols % tile_cols == 0

    @pytest.mark.fast
    @pytest.mark.parametrize("shape, tile_cols", [((0, 5), 4096), ((128, 3072), 3072)])
    def test_normal_generation_2d_rejected(self, shape, tile_cols) -> None:
        """An empty shape, and a tile width that is not a power of two."""
        with pytest.raises(AssertionError):
            normal_generation_2d(shape, tile_cols=tile_cols)
