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

"""Tests for the 5-D grid sample kernel using UnitTestFramework."""

from typing import Any, final

import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
import torch.nn.functional as F
from nkilib.experimental.vision.grid_sample import _GRID_SAMPLE_NKI_SUPPORTED
from nkilib.experimental.vision.grid_sample_3d import grid_sample_3d
from nkilib.experimental.vision.grid_sample_3d_torch import grid_sample_3d_torch_ref

from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Error allowed on top of twice torch's own fp32 error, relative to max(1, max |reference|): the rounding of a 16-bit
# output (half an ulp is 2^-8 of the value for bfloat16, 2^-11 for float16).
_TOL = {np.dtype(np.float32): 1e-5, np.dtype(nl.bfloat16): 2.0**-7, np.dtype(nl.float16): 2.0**-10}


def _grid_3d(rng, N, D, H, W, Do, Ho, Wo, kind, align_corners):
    """
    Normalized grid [N, Do, Ho, Wo, 3] (x, y, z). kind: flowV (the identity plus an independent random voxel flow of
    up to V voxels per axis, as a registration warp), random (uniform in [-1.3, 1.3]: a margin outside the input), far
    (uniform in [-50, 50]), affine (a random rotation about each axis, scale and shift, as a 3-D spatial transformer),
    identity (a resize to Do x Ho x Wo), ties (output voxel (i, j, k) samples source voxel (k - 0.5, j - 0.5, i - 0.5):
    every coordinate a rounding tie, exact when each normalization divisor is a power of two).
    """
    if kind == "random":
        return rng.uniform(-1.3, 1.3, (N, Do, Ho, Wo, 3))
    if kind == "far":
        return rng.uniform(-50.0, 50.0, (N, Do, Ho, Wo, 3))
    if kind in ("affine", "identity"):
        theta = np.zeros((N, 3, 4))
        theta[:, 0, 0] = theta[:, 1, 1] = theta[:, 2, 2] = 1.0
        if kind == "affine":
            for n in range(N):
                a, b, c = rng.uniform(-0.4, 0.4, 3)
                rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
                rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
                theta[n, :, :3] = rng.uniform(0.8, 1.2) * (rz @ ry @ rx)
            theta[:, :, 3] = rng.uniform(-0.2, 0.2, (N, 3))
        return F.affine_grid(torch.from_numpy(theta), [N, 1, Do, Ho, Wo], align_corners=align_corners).numpy()
    if kind == "ties":
        pz, py, px = np.meshgrid(np.arange(Do) - 0.5, np.arange(Ho) - 0.5, np.arange(Wo) - 0.5, indexing="ij")
        px, py, pz = (np.broadcast_to(p, (N, Do, Ho, Wo)) for p in (px, py, pz))
    else:
        v = float(kind[4:])
        pz, py, px = np.meshgrid(*(np.arange(s, dtype=np.float64) for s in (Do, Ho, Wo)), indexing="ij")
        px = px[None] * (W - 1) / max(Wo - 1, 1) + rng.uniform(-v, v, (N, Do, Ho, Wo))
        py = py[None] * (H - 1) / max(Ho - 1, 1) + rng.uniform(-v, v, (N, Do, Ho, Wo))
        pz = pz[None] * (D - 1) / max(Do - 1, 1) + rng.uniform(-v, v, (N, Do, Ho, Wo))
    out = []
    for p, size in ((px, W), (py, H), (pz, D)):
        if align_corners:
            out.append(p * 2.0 / max(size - 1, 1) - 1.0)
        else:
            out.append((p * 2.0 + 1.0) / size - 1.0)
    return np.stack(out, -1)


def _source_coords(g, size, align_corners):
    """Unnormalized fp32 coordinates, ATen's operation order (the padding mode does not move a tie)."""
    g = g.astype(np.float32)
    if align_corners:
        return (g + np.float32(1.0)) * np.float32(0.5) * np.float32(size - 1)
    return ((g + np.float32(1.0)) * np.float32(size) - np.float32(1.0)) * np.float32(0.5)


def generate_grid_sample_3d_inputs(N, C, D, H, W, Do, Ho, Wo, kind, mode, align_corners, dtype, seed):
    """Input [N, C, D, H, W] (normal) and grid [N, Do, Ho, Wo, 3] in dtype. Nearest grids keep clear of rounding ties,
    where float32 and float64 coordinates may round to different voxels, except kind ties, whose ties are exact."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((N, C, D, H, W)).astype(np.float32).astype(dtype)
    g = _grid_3d(rng, N, D, H, W, Do, Ho, Wo, kind, align_corners).astype(np.float32).astype(dtype).astype(np.float64)
    if mode == "nearest" and kind != "ties":
        for d, size in ((0, W), (1, H), (2, D)):
            for _ in range(4):
                pix = _source_coords(g[..., d], size, align_corners).astype(np.float64)
                tie = np.abs(pix - np.floor(pix) - 0.5) < 0.02
                g[..., d] = np.where(tie, g[..., d] + 0.37 / max(size, 1), g[..., d])
                g = g.astype(np.float32).astype(dtype).astype(np.float64)
    return np.ascontiguousarray(x), np.ascontiguousarray(g.astype(np.float32).astype(dtype))


def _as_array(raw, dtype, shape):
    """A kernel output handed to a custom validator (raw bytes) as an array."""
    return np.frombuffer(np.asarray(raw).tobytes(), dtype=dtype).reshape(shape)


def _grid_sample_3d_comparator(inputs, mode, padding_mode, align_corners):
    """
    The output against torch's grid_sample in float64 on the same (16-bit rounded) values: the error may not exceed
    twice torch's own float32 error, nor the dtype's tolerance relative to max(1, max |reference|).
    """

    def comparator(golden, output_tensors):
        x = torch.from_numpy(inputs["input"].astype(np.float64))
        g = torch.from_numpy(inputs["grid"].astype(np.float64))
        dtype = inputs["dtype"]
        ref = F.grid_sample(x, g, mode=mode, padding_mode=padding_mode, align_corners=align_corners).numpy()
        r32 = F.grid_sample(
            x.float(), g.float(), mode=mode, padding_mode=padding_mode, align_corners=align_corners
        ).double()
        err32 = float(np.abs(r32.numpy() - ref).max())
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
GRID_SAMPLE_3D_PARAM_NAMES = "batch, channels, depth, height, width, out_depth, out_height, out_width, kind, mode, padding_mode, align_corners, dtype, lnc"
GRID_SAMPLE_3D_PARAMS = [
    # registration warps (one channel, a voxel flow, align_corners as VoxelMorph): the oct layout, LNC 1 and 2
    pytest.param(1, 1, 32, 40, 48, 32, 40, 48, "flow3", "bilinear", "zeros", True, _F32, 1, marks=pytest.mark.fast),
    (1, 2, 24, 32, 40, 24, 32, 40, "flow2", "bilinear", "border", True, _F32, 2),
    (1, 3, 20, 24, 28, 20, 24, 28, "flow2", "bilinear", "zeros", True, _F32, 1),
    # every padding mode and corner convention with samples outside the input; far grids
    pytest.param(2, 3, 16, 20, 24, 12, 14, 16, "random", "bilinear", "zeros", False, _F32, 1, marks=pytest.mark.fast),
    (2, 3, 16, 20, 24, 12, 14, 16, "random", "bilinear", "zeros", True, _F32, 2),
    (1, 3, 16, 16, 16, 16, 16, 16, "random", "bilinear", "reflection", True, _F32, 1),
    (1, 3, 16, 16, 16, 16, 16, 16, "random", "bilinear", "reflection", False, _F32, 2),
    (1, 4, 13, 17, 19, 10, 12, 14, "random", "bilinear", "border", False, _F32, 1),
    (2, 2, 8, 10, 12, 6, 6, 6, "far", "bilinear", "zeros", False, _F32, 1),
    (2, 2, 8, 10, 12, 6, 6, 6, "far", "bilinear", "border", True, _F32, 2),
    (2, 2, 8, 10, 12, 6, 6, 6, "far", "bilinear", "reflection", False, _F32, 1),
    # reflection of unequal extents in the sample layout (one axis at a time)
    (1, 2, 12, 16, 20, 16, 16, 16, "random", "bilinear", "reflection", False, _F32, 1),
    # 3-D spatial transformers and resizes
    (4, 2, 16, 16, 16, 16, 16, 16, "affine", "bilinear", "zeros", False, _F32, 1),
    (1, 3, 12, 16, 20, 24, 32, 40, "identity", "bilinear", "border", False, _F32, 2),
    # nearest (round half to even), each padding mode, exact ties
    pytest.param(2, 3, 16, 20, 24, 12, 14, 16, "random", "nearest", "zeros", False, _F32, 1, marks=pytest.mark.fast),
    (1, 4, 10, 12, 14, 8, 9, 10, "random", "nearest", "border", True, _F32, 2),
    (2, 3, 5, 6, 7, 4, 5, 6, "random", "nearest", "reflection", True, _F32, 1),
    pytest.param(1, 1, 16, 20, 24, 12, 14, 16, "random", "nearest", "zeros", False, _F32, 1, id="nearest_one_channel"),
    (1, 2, 8, 8, 8, 9, 9, 9, "ties", "nearest", "zeros", True, _F32, 1),
    (1, 2, 8, 8, 8, 9, 9, 9, "ties", "nearest", "reflection", False, _F32, 2),
    # ... in the sample layout (chunks of 128 x 32 voxels)
    (1, 3, 16, 18, 20, 16, 16, 16, "random", "nearest", "zeros", False, _F32, 2),
    (1, 2, 12, 16, 20, 16, 16, 16, "random", "nearest", "reflection", True, _F32, 1),
    (1, 2, 16, 16, 16, 16, 16, 16, "ties", "nearest", "border", False, _F32, 1),
    # 16-bit inputs
    pytest.param(1, 4, 24, 32, 32, 24, 32, 32, "flow2", "bilinear", "border", True, _BF16, 1, marks=pytest.mark.fast),
    (1, 8, 16, 16, 16, 16, 16, 16, "random", "bilinear", "zeros", False, _F16, 2),
    pytest.param(1, 8, 16, 16, 16, 16, 16, 16, "random", "bilinear", "zeros", False, _F16, 1, id="float16_3d"),
    (2, 4, 12, 12, 12, 12, 12, 12, "random", "nearest", "zeros", False, _BF16, 1),
    (1, 3, 16, 16, 16, 16, 16, 16, "random", "nearest", "border", True, _BF16, 2),
    # point sampling from a large volume (the plain layout: 8 gathered rows per sample), as a voxel-grid radiance field
    (1, 12, 48, 48, 48, 1, 1, 4096, "random", "bilinear", "zeros", True, _F32, 1),
    (1, 12, 48, 48, 48, 1, 1, 4096, "random", "bilinear", "zeros", True, _BF16, 2),
    (1, 4, 48, 48, 48, 1, 1, 4096, "random", "bilinear", "border", False, _F32, 2),
    # many channels, stored channel-major through the Tensor Engine
    (1, 160, 8, 8, 8, 8, 8, 8, "random", "bilinear", "zeros", False, _F32, 1),
    pytest.param(1, 2, 48, 48, 48, 1, 1, 1024, "random", "bilinear", "zeros", True, _F32, 1, id="plain_blend8"),
    pytest.param(1, 16, 12, 12, 12, 12, 12, 12, "random", "bilinear", "zeros", False, _F32, 1, id="oct_no_blend8"),
    pytest.param(1, 8, 4, 160, 200, 4, 80, 80, "random", "bilinear", "zeros", False, _F32, 1, id="interior_build_tiles"),
    (1, 64, 16, 16, 16, 16, 16, 16, "flow1", "bilinear", "border", True, _BF16, 2),
    (1, 300, 6, 6, 6, 6, 6, 6, "random", "nearest", "reflection", False, _F32, 1),
    # a build of more slices than are unrolled (a device loop over slices), and more chunks than are unrolled
    (1, 1, 40, 24, 24, 40, 24, 24, "flow2", "bilinear", "zeros", True, _F32, 1),
    (1, 1, 96, 160, 160, 96, 160, 160, "flow3", "bilinear", "zeros", True, _F32, 2),
    (1, 1, 128, 128, 160, 128, 128, 160, "flow2", "bilinear", "border", True, _F32, 1),
    # edges of the shape range: 1 x 1 x 1 inputs, single slices, rows and columns
    (1, 1, 1, 1, 1, 1, 1, 1, "random", "bilinear", "zeros", False, _F32, 1),
    pytest.param(1, 2, 1, 5, 7, 3, 3, 3, "random", "bilinear", "reflection", True, _F32, 1, marks=pytest.mark.fast),
    (3, 3, 4, 1, 6, 2, 3, 4, "random", "bilinear", "border", False, _F32, 2),
]

# Calls the kernel rejects while tracing: (..., expected error message fragment).
GRID_SAMPLE_3D_VALIDATION_ERROR_PARAMS = [
    (1, 1, 256, 256, 256, 2, 2, 2, "random", "bilinear", "zeros", False, _F32, 1, "past fp32 index arithmetic"),
    pytest.param(1, 16384, 2, 2, 2, 2, 2, 2, "random", "nearest", "zeros", False, _F32, 1, "do not fit in SBUF", marks=pytest.mark.fast),
]

# A small valid call, for the target and option checks (the arguments of _run after the platform).
_TARGET_CHECK_CALL = (1, 3, 4, 4, 4, 4, 4, 4, "random", "bilinear", "zeros", False, _F32, 1)
# fmt: on


@pytest_test_metadata(name="GridSample3d")
@pytest_marks(["vision", "grid_sample"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@pytest.mark.skipif(
    not _GRID_SAMPLE_NKI_SUPPORTED,
    reason="grid_sample_3d needs nki 0.7.0 or later (Neuron SDK 2.33): earlier releases reject its batched indirect "
    "DMA gathers",
)
@final
class TestGridSample3dKernel:
    """Test class for the 5-D grid sample kernel using UnitTestFramework."""

    def _run(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        N: int,
        C: int,
        D: int,
        H: int,
        W: int,
        Do: int,
        Ho: int,
        Wo: int,
        kind: str,
        mode: str,
        padding_mode: str,
        align_corners: bool,
        dtype,
        lnc: int,
        overrides: dict | None = None,
    ) -> None:
        """Run a grid_sample_3d test against the fp64 torch reference (overrides replace kernel arguments)."""
        inputs = {}

        def input_generator(test_config):
            x, g = generate_grid_sample_3d_inputs(
                N, C, D, H, W, Do, Ho, Wo, kind, mode, align_corners, dtype, seed=N * 131 + D * 17 + H * 7 + Wo
            )
            inputs.update(input=x.astype(np.float32), grid=g.astype(np.float32), dtype=np.dtype(dtype))
            args = {"input": x, "grid": g, "mode": mode, "padding_mode": padding_mode, "align_corners": align_corners}
            args.update(overrides or {})
            return args

        def output_tensors(kernel_input):
            return {"output": np.zeros((N, C, Do, Ho, Wo), dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=grid_sample_3d,
            torch_ref=torch_ref_wrapper(grid_sample_3d_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=_grid_sample_3d_comparator(inputs, mode, padding_mode, align_corners),
        )

    @pytest.mark.parametrize(GRID_SAMPLE_3D_PARAM_NAMES, GRID_SAMPLE_3D_PARAMS)
    def test_grid_sample_3d(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        depth: int,
        height: int,
        width: int,
        out_depth: int,
        out_height: int,
        out_width: int,
        kind: str,
        mode: str,
        padding_mode: str,
        align_corners: bool,
        dtype,
        lnc: int,
    ) -> None:
        """grid_sample_3d of registration warps, transformers, resizes and point samples against the fp64 reference."""
        self._run(
            test_manager,
            platform_target,
            batch,
            channels,
            depth,
            height,
            width,
            out_depth,
            out_height,
            out_width,
            kind,
            mode,
            padding_mode,
            align_corners,
            dtype,
            lnc,
        )

    @pytest.mark.parametrize(GRID_SAMPLE_3D_PARAM_NAMES + ", error_match", GRID_SAMPLE_3D_VALIDATION_ERROR_PARAMS)
    def test_grid_sample_3d_validation_errors(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        depth: int,
        height: int,
        width: int,
        out_depth: int,
        out_height: int,
        out_width: int,
        kind: str,
        mode: str,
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
                depth,
                height,
                width,
                out_depth,
                out_height,
                out_width,
                kind,
                mode,
                padding_mode,
                align_corners,
                dtype,
                lnc,
            )

    @pytest.mark.fast
    @pytest.mark.parametrize(
        "overrides, error_match",
        [({"mode": "bicubic"}, "mode must be one of"), ({"padding_mode": "circular"}, "padding_mode must be one of")],
    )
    def test_grid_sample_3d_rejects_options(
        self, test_manager: Orchestrator, platform_target: Platforms, overrides: dict, error_match: str
    ) -> None:
        """Modes and padding modes outside the supported set are rejected while tracing."""
        with pytest.raises(Exception, match=error_match):
            self._run(test_manager, platform_target, *_TARGET_CHECK_CALL, overrides=overrides)

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=_SUPPORTED_PLATFORMS)
    def test_grid_sample_3d_rejects_other_targets(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """Targets other than trn2 and trn3 are rejected while tracing."""
        with pytest.raises(Exception, match="supports trn2 and trn3"):
            self._run(test_manager, platform_target, *_TARGET_CHECK_CALL)
