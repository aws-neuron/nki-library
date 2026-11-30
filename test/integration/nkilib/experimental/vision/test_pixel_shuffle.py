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

"""Tests for the pixel_shuffle and pixel_unshuffle kernels using UnitTestFramework."""

from typing import Any, final

import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
import torch.nn.functional as F
from nkilib.experimental.vision.pixel_shuffle import (
    pixel_shuffle,
    pixel_shuffle_supported,
    pixel_unshuffle,
    pixel_unshuffle_supported,
)
from nkilib.experimental.vision.pixel_shuffle_torch import pixel_shuffle_torch_ref, pixel_unshuffle_torch_ref

from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_DTYPE_NAMES = {np.dtype(np.float32): "float32", np.dtype(nl.bfloat16): "bfloat16", np.dtype(nl.float16): "float16"}
# The kernels reject every target but trn2 while tracing.
_UNSUPPORTED_PLATFORMS = [platform for platform in Platforms if platform != Platforms.TRN2]


def _bits(a: np.ndarray) -> np.ndarray:
    """An array's raw bit patterns (exact comparison, NaN payloads and signed zeros included)."""
    a = np.ascontiguousarray(a)
    return a.view(np.uint32 if a.dtype.itemsize == 4 else np.uint16)


def _exact_comparator(inputs: dict, shuffle: bool, r: int):
    """The output must equal torch's permutation of the same input bit for bit."""

    def comparator(golden, output_tensors):
        x = inputs["input"]
        idx = np.arange(x.size, dtype=np.int64).reshape(x.shape)
        t = torch.from_numpy(idx)
        perm = (F.pixel_shuffle(t, r) if shuffle else F.pixel_unshuffle(t, r)).numpy()
        ref = _bits(x).reshape(-1)[perm.reshape(-1)].reshape(perm.shape)

        class _Out(CustomValidator):
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                got = np.frombuffer(np.asarray(inference_output).tobytes(), dtype=ref.dtype).reshape(ref.shape)
                wrong = int((got != ref).sum())
                self._print_with_log(f"output: {wrong} of {ref.size} elements differ from torch bit for bit")
                return wrong == 0

        return {"output": CustomValidatorWithOutputTensorData(validator=_Out, output_ndarray=output_tensors["output"])}

    return comparator


def _special_values(shape: tuple, dtype) -> np.ndarray:
    """Random values with signed zeros, infinities, NaNs and subnormals mixed in (a permutation must keep them)."""
    rng = np.random.default_rng(int(np.prod(shape)) % 9973)
    x = rng.standard_normal(shape).astype(np.float32)
    flat = x.reshape(-1)
    specials = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-40, -1e-40], dtype=np.float32)
    picks = rng.integers(0, flat.size, size=min(flat.size, 64))
    flat[picks] = specials[np.arange(picks.size) % specials.size]
    return x.astype(dtype)


# fmt: off
PIXEL_SHUFFLE_PARAM_NAMES = "shape, r, shuffle, dtype, lnc"
PIXEL_SHUFFLE_PARAMS = [
    # pixel_shuffle: block-major and plane-major tiles, partial blocks, leading dims, factors 1 to 8, every dtype
    pytest.param((1, 16, 9, 13), 2, True, nl.float32, 1, marks=pytest.mark.fast),
    ((1, 256, 180, 320), 2, True, nl.float32, 1),
    ((1, 256, 180, 320), 2, True, nl.bfloat16, 2),
    ((1, 256, 180, 320), 2, True, nl.bfloat16, 1),
    ((1, 12, 540, 960), 2, True, nl.float32, 2),
    ((1, 12, 540, 960), 2, True, nl.float32, 1),
    ((1, 27, 360, 640), 3, True, nl.float16, 1),
    ((1, 64, 64, 64), 4, True, nl.float32, 2),
    ((1, 64, 64, 64), 4, True, nl.float32, 1),
    ((2, 3, 36, 5, 7), 2, True, nl.float32, 1),
    ((8, 3, 13), 2, True, nl.bfloat16, 1),
    ((1, 256, 3, 5), 8, True, nl.float32, 2),
    ((1, 256, 3, 5), 8, True, nl.float32, 1),
    ((1, 4, 7, 9000), 2, True, nl.float32, 1),
    ((1, 520, 7, 11), 2, True, nl.float16, 2),
    ((1, 520, 7, 11), 2, True, nl.float16, 1),
    ((2, 5, 7, 9), 1, True, nl.float32, 2),
    ((2, 5, 7, 9), 1, True, nl.float32, 1),
    # pixel_unshuffle
    pytest.param((1, 3, 64, 96), 2, False, nl.float32, 1, marks=pytest.mark.fast),
    ((1, 3, 640, 640), 2, False, nl.float32, 1),
    ((1, 16, 128, 128), 2, False, nl.bfloat16, 2),
    ((1, 16, 128, 128), 2, False, nl.bfloat16, 1),
    ((8, 3, 224, 224), 4, False, nl.float32, 2),
    ((8, 3, 224, 224), 4, False, nl.float32, 1),
    ((1, 64, 256, 256), 2, False, nl.float16, 1),
    ((1, 2, 45, 81), 3, False, nl.float32, 1),
    ((2, 2, 3, 14, 18000), 2, False, nl.float32, 2),
    ((2, 2, 3, 14, 18000), 2, False, nl.float32, 1),
    ((1, 130, 4, 6), 2, False, nl.bfloat16, 1),
    ((2, 5, 7, 9), 1, False, nl.float32, 1),
]

# Calls the kernels reject while tracing: (..., expected error message fragment).
PIXEL_SHUFFLE_REJECT_PARAMS = [
    pytest.param((1, 6, 4, 4), 2, True, nl.float32, 1, "divisible by the factor squared", marks=pytest.mark.fast),
    ((1, 3, 5, 4), 2, False, nl.float32, 1, "must be divisible"),
]
# fmt: on


@pytest_test_metadata(name="PixelShuffle")
@pytest_marks(["vision", "pixel_shuffle"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@final
class TestPixelShuffleKernel:
    """Test class for the pixel_shuffle and pixel_unshuffle kernels using UnitTestFramework."""

    def _run(self, test_manager: Orchestrator, platform_target: Platforms, shape, r, shuffle, dtype, lnc) -> None:
        """Run either kernel against torch, bit for bit."""
        inputs = {}
        t = torch.zeros(shape, device="meta")
        try:
            out_shape = tuple((F.pixel_shuffle(t, r) if shuffle else F.pixel_unshuffle(t, r)).shape)
        except Exception:  # noqa: BLE001 -- torch rejects the call: the kernel must reject it too
            out_shape = tuple(shape)

        def input_generator(test_config):
            x = _special_values(shape, dtype)
            inputs.update(input=x)
            key = "upscale_factor" if shuffle else "downscale_factor"
            return {"input": x, key: r}

        def output_tensors(kernel_input):
            return {"output": np.zeros(out_shape, dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=pixel_shuffle if shuffle else pixel_unshuffle,
            torch_ref=torch_ref_wrapper(pixel_shuffle_torch_ref if shuffle else pixel_unshuffle_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=_exact_comparator(inputs, shuffle, r),
        )

    @pytest.mark.parametrize(PIXEL_SHUFFLE_PARAM_NAMES, PIXEL_SHUFFLE_PARAMS)
    def test_pixel_shuffle(
        self, test_manager: Orchestrator, platform_target: Platforms, shape, r, shuffle, dtype, lnc
    ) -> None:
        """Both kernels against torch bit for bit (special values included); the call must be supported."""
        check = pixel_shuffle_supported if shuffle else pixel_unshuffle_supported
        ok, reason = check(shape, r, dtype=_DTYPE_NAMES[np.dtype(dtype)], lnc=lnc)
        assert ok, reason
        self._run(test_manager, platform_target, shape, r, shuffle, dtype, lnc)

    @pytest.mark.parametrize(PIXEL_SHUFFLE_PARAM_NAMES + ", error_match", PIXEL_SHUFFLE_REJECT_PARAMS)
    def test_pixel_shuffle_rejects(
        self, test_manager: Orchestrator, platform_target: Platforms, shape, r, shuffle, dtype, lnc, error_match
    ) -> None:
        """Calls torch rejects are rejected while tracing, with the reason the support check gives."""
        check = pixel_shuffle_supported if shuffle else pixel_unshuffle_supported
        ok, reason = check(shape, r, dtype=_DTYPE_NAMES[np.dtype(dtype)], lnc=lnc)
        assert not ok and error_match in reason, reason
        with pytest.raises(Exception, match=error_match):
            self._run(test_manager, platform_target, shape, r, shuffle, dtype, lnc)

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=[Platforms.TRN2])
    def test_pixel_shuffle_rejects_other_targets(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """The kernels are validated on trn2 only; any other target is rejected while tracing."""
        with pytest.raises(Exception, match="supports trn2"):
            self._run(test_manager, platform_target, (1, 4, 8, 8), 2, True, nl.float32, 1)
