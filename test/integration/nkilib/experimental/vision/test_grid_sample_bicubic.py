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

"""Tests for the bicubic grid sample kernel using UnitTestFramework."""

from typing import Any, final

import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
import torch.nn.functional as F
from nkilib.experimental.vision.grid_sample import _GRID_SAMPLE_NKI_SUPPORTED
from nkilib.experimental.vision.grid_sample_bicubic import grid_sample_bicubic
from nkilib.experimental.vision.grid_sample_bicubic_torch import grid_sample_bicubic_torch_ref

from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Error allowed on top of twice torch's own fp32 error, relative to max(1, max |reference|): the rounding of a 16-bit
# output (half an ulp is 2^-8 of the value for bfloat16, 2^-11 for float16).
_TOL = {np.dtype(np.float32): 1e-5, np.dtype(nl.bfloat16): 2.0**-7, np.dtype(nl.float16): 2.0**-10}


def _grid_2d(rng, N, H, W, Ho, Wo, kind, align_corners):
    """
    Normalized grid [N, Ho, Wo, 2] (x, y). kind: flowD (the identity plus an independent random pixel flow of up to
    D pixels per axis, as an image warp), random (uniform in [-1.3, 1.3]: a margin outside the input), far (uniform
    in [-50, 50]: almost every sample outside), affine (a random rotation, scale and shift, as an augmentation or a
    spatial transformer), identity (a resize to Ho x Wo).
    """
    if kind == "random":
        return rng.uniform(-1.3, 1.3, (N, Ho, Wo, 2))
    if kind == "far":
        return rng.uniform(-50.0, 50.0, (N, Ho, Wo, 2))
    if kind in ("affine", "identity"):
        theta = np.zeros((N, 2, 3))
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        if kind == "affine":
            ang = rng.uniform(-0.6, 0.6, N)
            sc = rng.uniform(0.75, 1.25, N)
            theta[:, 0, 0] = sc * np.cos(ang)
            theta[:, 0, 1] = -sc * np.sin(ang)
            theta[:, 1, 0] = sc * np.sin(ang)
            theta[:, 1, 1] = sc * np.cos(ang)
            theta[:, :, 2] = rng.uniform(-0.2, 0.2, (N, 2))
        return F.affine_grid(torch.from_numpy(theta), [N, 1, Ho, Wo], align_corners=align_corners).numpy()
    d = float(kind[4:])
    py, px = np.meshgrid(np.arange(Ho, dtype=np.float64), np.arange(Wo, dtype=np.float64), indexing="ij")
    px = px[None] * (W - 1) / max(Wo - 1, 1) + rng.uniform(-d, d, (N, Ho, Wo))
    py = py[None] * (H - 1) / max(Ho - 1, 1) + rng.uniform(-d, d, (N, Ho, Wo))
    if align_corners:
        return np.stack([px * 2.0 / max(W - 1, 1) - 1.0, py * 2.0 / max(H - 1, 1) - 1.0], -1)
    return np.stack([(px * 2.0 + 1.0) / W - 1.0, (py * 2.0 + 1.0) / H - 1.0], -1)


def generate_grid_sample_bicubic_inputs(N, C, H, W, Ho, Wo, kind, align_corners, dtype, seed):
    """Input [N, C, H, W] (normal) and grid [N, Ho, Wo, 2] in dtype."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((N, C, H, W)).astype(np.float32).astype(dtype)
    g = _grid_2d(rng, N, H, W, Ho, Wo, kind, align_corners).astype(np.float32).astype(dtype)
    return np.ascontiguousarray(x), np.ascontiguousarray(g)


def _as_array(raw, dtype, shape):
    """A kernel output handed to a custom validator (raw bytes) as an array."""
    return np.frombuffer(np.asarray(raw).tobytes(), dtype=dtype).reshape(shape)


def _grid_sample_bicubic_comparator(inputs, padding_mode, align_corners):
    """
    The output against torch's bicubic grid_sample in float64 on the same (16-bit rounded) values: the error may not
    exceed twice torch's own float32 error, nor the dtype's tolerance relative to max(1, max |reference|).
    """

    def comparator(golden, output_tensors):
        x = torch.from_numpy(inputs["input"].astype(np.float64))
        g = torch.from_numpy(inputs["grid"].astype(np.float64))
        dtype = inputs["dtype"]
        kw = {"mode": "bicubic", "padding_mode": padding_mode, "align_corners": align_corners}
        ref = F.grid_sample(x, g, **kw).numpy()
        err32 = float(np.abs(F.grid_sample(x.float(), g.float(), **kw).double().numpy() - ref).max())
        bar = max(2.0 * err32, _TOL[np.dtype(dtype)] * max(1.0, float(np.abs(ref).max())))

        class _Out(CustomValidator):
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                out = _as_array(inference_output, dtype, ref.shape).astype(np.float64)
                finite = bool(np.isfinite(out).all())
                err = float(np.abs(out - ref).max())
                self._print_with_log(
                    f"output: max |out - ref| = {err:.3e} (bar {bar:.3e}, torch fp32 {err32:.3e}), finite = {finite}"
                )
                return finite and err <= bar

        return {"output": CustomValidatorWithOutputTensorData(validator=_Out, output_ndarray=output_tensors["output"])}

    return comparator


# The kernels compile for trn2 and trn3 (NeuronCore-v3 and v4) and reject every other target while tracing.
_UNSUPPORTED_PLATFORMS = [Platforms.TRN1]
_SUPPORTED_PLATFORMS = [platform for platform in Platforms if platform not in _UNSUPPORTED_PLATFORMS]
_F32 = nl.float32
_BF16 = nl.bfloat16
_F16 = nl.float16

# fmt: off
GRID_SAMPLE_BICUBIC_PARAM_NAMES = "batch, channels, height, width, out_height, out_width, kind, padding_mode, align_corners, dtype, lnc"
GRID_SAMPLE_BICUBIC_PARAMS = [
    # image warps, both padding modes and corner conventions, samples outside the input, far grids
    pytest.param(1, 3, 32, 40, 32, 40, "flow2", "zeros", False, _F32, 1, marks=pytest.mark.fast),
    pytest.param(2, 3, 24, 28, 20, 22, "random", "border", False, _F32, 1, marks=pytest.mark.fast),
    (2, 3, 24, 28, 20, 22, "random", "zeros", True, _F32, 2),
    (1, 4, 17, 19, 33, 35, "random", "border", True, _F32, 2),
    (2, 2, 10, 12, 8, 8, "far", "zeros", False, _F32, 1),
    (2, 2, 10, 12, 8, 8, "far", "border", True, _F32, 2),
    # augmentations and spatial transformers, upscales and downscales
    (4, 3, 32, 32, 32, 32, "affine", "zeros", True, _F32, 1),
    (1, 3, 32, 48, 64, 96, "identity", "border", False, _F32, 2),
    (2, 3, 64, 64, 30, 30, "identity", "zeros", True, _F32, 1),
    # the sample layout (chunks of 128 x 32 pixels)
    (1, 3, 64, 64, 64, 64, "flow1", "border", True, _F32, 1),
    (1, 1, 128, 128, 128, 128, "flow2", "zeros", False, _F32, 2),
    (2, 3, 96, 80, 96, 80, "affine", "border", False, _F32, 2),
    # 16-bit inputs
    pytest.param(1, 3, 48, 64, 48, 64, "flow2", "border", True, _BF16, 1, marks=pytest.mark.fast),
    (1, 4, 32, 32, 32, 32, "random", "zeros", False, _F16, 2),
    (2, 3, 20, 20, 16, 16, "affine", "border", False, _BF16, 1),
    (1, 2, 64, 64, 64, 64, "random", "zeros", True, _F16, 1),
    # many channels, stored channel-major through the Tensor Engine (the index layout); build tiles of one entry
    (1, 64, 16, 16, 16, 16, "random", "zeros", False, _F32, 1),
    (1, 160, 8, 8, 8, 8, "random", "border", True, _BF16, 2),
    (1, 300, 6, 6, 6, 6, "random", "zeros", False, _F32, 1),
    # rows wider than a build tile; a last build tile wholly right of the input (81 + 4 = 85 entries per tile)
    (1, 3, 6, 600, 16, 64, "random", "border", False, _F32, 1),
    (1, 3, 9, 81, 12, 40, "random", "border", True, _F32, 1),
    # interior row bands, split between the programs; more than are unrolled: a device loop over them
    (1, 3, 300, 40, 64, 64, "random", "border", False, _F32, 2),
    (1, 1, 1300, 8, 64, 64, "random", "zeros", False, _F32, 1),
    pytest.param(1, 4, 300, 1200, 32, 32, "random", "zeros", False, _F32, 1, id="interior_build_tiles"),
    (1, 2, 2300, 6, 64, 64, "random", "border", True, _F32, 2),
    # more chunks than are unrolled: a device loop over them
    (1, 1, 384, 384, 1536, 1536, "identity", "border", True, _F32, 1),
    # edges of the shape range: 1 x 1 inputs, single rows and columns
    (1, 1, 1, 1, 1, 1, "random", "zeros", False, _F32, 1),
    (1, 2, 1, 5, 3, 3, "random", "border", True, _F32, 1),
    (3, 3, 4, 1, 3, 4, "random", "border", False, _F32, 2),
]

# Calls the kernel rejects while tracing: (..., expected error message fragment).
GRID_SAMPLE_BICUBIC_VALIDATION_ERROR_PARAMS = [
    (1, 1, 4096, 4096, 2, 2, "random", "zeros", False, _F32, 1, "past fp32 index arithmetic"),
    (4096, 256, 1, 1, 1, 1, "random", "zeros", False, _F32, 1, "would pass 2 GiB"),
    pytest.param(1, 1024, 2, 2, 2, 2, "random", "zeros", False, _F32, 1, "do not fit in SBUF", marks=pytest.mark.fast),
]

# A small valid call, for the target and option checks (the arguments of _run after the platform).
_TARGET_CHECK_CALL = (1, 3, 8, 8, 8, 8, "random", "zeros", False, _F32, 1)
# fmt: on


@pytest_test_metadata(name="GridSampleBicubic")
@pytest_marks(["vision", "grid_sample"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@pytest.mark.skipif(
    not _GRID_SAMPLE_NKI_SUPPORTED,
    reason="grid_sample_bicubic needs nki 0.7.0 or later (Neuron SDK 2.33): earlier releases reject its batched "
    "indirect DMA gathers",
)
@final
class TestGridSampleBicubicKernel:
    """Test class for the bicubic grid sample kernel using UnitTestFramework."""

    def _run(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        N: int,
        C: int,
        H: int,
        W: int,
        Ho: int,
        Wo: int,
        kind: str,
        padding_mode: str,
        align_corners: bool,
        dtype,
        lnc: int,
        overrides: dict | None = None,
    ) -> None:
        """Run a grid_sample_bicubic test against the fp64 torch reference (overrides replace kernel arguments)."""
        inputs = {}

        def input_generator(test_config):
            x, g = generate_grid_sample_bicubic_inputs(
                N, C, H, W, Ho, Wo, kind, align_corners, dtype, seed=N * 131 + C * 17 + H * 7 + Wo
            )
            inputs.update(input=x.astype(np.float32), grid=g.astype(np.float32), dtype=np.dtype(dtype))
            args = {"input": x, "grid": g, "padding_mode": padding_mode, "align_corners": align_corners}
            args.update(overrides or {})
            return args

        def output_tensors(kernel_input):
            return {"output": np.zeros((N, C, Ho, Wo), dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=grid_sample_bicubic,
            torch_ref=torch_ref_wrapper(grid_sample_bicubic_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=_grid_sample_bicubic_comparator(inputs, padding_mode, align_corners),
        )

    @pytest.mark.parametrize(GRID_SAMPLE_BICUBIC_PARAM_NAMES, GRID_SAMPLE_BICUBIC_PARAMS)
    def test_grid_sample_bicubic(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        height: int,
        width: int,
        out_height: int,
        out_width: int,
        kind: str,
        padding_mode: str,
        align_corners: bool,
        dtype,
        lnc: int,
    ) -> None:
        """grid_sample_bicubic of warps, augmentations, resizes and wide channels against the fp64 reference."""
        self._run(
            test_manager,
            platform_target,
            batch,
            channels,
            height,
            width,
            out_height,
            out_width,
            kind,
            padding_mode,
            align_corners,
            dtype,
            lnc,
        )

    @pytest.mark.parametrize(
        GRID_SAMPLE_BICUBIC_PARAM_NAMES + ", error_match", GRID_SAMPLE_BICUBIC_VALIDATION_ERROR_PARAMS
    )
    def test_grid_sample_bicubic_validation_errors(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        height: int,
        width: int,
        out_height: int,
        out_width: int,
        kind: str,
        padding_mode: str,
        align_corners: bool,
        dtype,
        lnc: int,
        error_match: str,
    ) -> None:
        """
        Unsupported calls are rejected by input validation. The kernel_assert fires during tracing, which the test
        framework re-raises wrapped in a CompilationException, so this matches on the message.
        """
        with pytest.raises(Exception, match=error_match):
            self._run(
                test_manager,
                platform_target,
                batch,
                channels,
                height,
                width,
                out_height,
                out_width,
                kind,
                padding_mode,
                align_corners,
                dtype,
                lnc,
            )

    @pytest.mark.fast(cases=[{"padding_mode": "reflection"}])
    @pytest.mark.parametrize("padding_mode", ["reflection", "circular"])
    def test_grid_sample_bicubic_rejects_padding_modes(
        self, test_manager: Orchestrator, platform_target: Platforms, padding_mode: str
    ) -> None:
        """Padding modes other than zeros and border (reflection included) are rejected while tracing."""
        with pytest.raises(Exception, match="padding_mode must be one of"):
            self._run(test_manager, platform_target, *_TARGET_CHECK_CALL, overrides={"padding_mode": padding_mode})

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=_SUPPORTED_PLATFORMS)
    def test_grid_sample_bicubic_rejects_other_targets(
        self, test_manager: Orchestrator, platform_target: Platforms
    ) -> None:
        """Targets other than trn2 and trn3 are rejected while tracing."""
        with pytest.raises(Exception, match="supports trn2 and trn3"):
            self._run(test_manager, platform_target, *_TARGET_CHECK_CALL)
