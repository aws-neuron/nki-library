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

"""Tests for the RoI Align kernel using UnitTestFramework."""

from typing import Any, final

import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
from nkilib.experimental.vision.grid_sample import _GRID_SAMPLE_NKI_SUPPORTED
from nkilib.experimental.vision.roi_align import roi_align
from nkilib.experimental.vision.roi_align_torch import roi_align_torch_math, roi_align_torch_ref

from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Error allowed on top of twice torchvision's own fp32 error, relative to max(1, max |reference|): the rounding of a
# 16-bit output (half an ulp is 2^-8 of the value for bfloat16, 2^-11 for float16).
_TOL = {np.dtype(np.float32): 1e-5, np.dtype(nl.bfloat16): 2.0**-7, np.dtype(nl.float16): 2.0**-10}


def generate_roi_align_inputs(N, C, H, W, K, spatial_scale, kind, dtype, rois_dtype, seed):
    """
    Input [N, C, H, W] (normal) and regions [K, 5] (batch index, x1, y1, x2, y2 in box coordinates: input pixels over
    spatial_scale). kind: boxes (detector proposals: corners anywhere from 10% outside the image, sizes up to the
    image, a few boxes wholly outside it, one tiny, one empty and one the whole image), tiny (boxes of under 2 pixels,
    so that samples share taps), far (boxes far outside the image).
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((N, C, H, W)).astype(np.float32).astype(dtype)
    b = rng.integers(0, N, K).astype(np.float64)
    if kind == "far":
        xy = rng.uniform(-3.0, 4.0, (K, 2)) * np.array([W, H])
        wh = rng.uniform(0.0, 1.0, (K, 2)) * np.array([W, H])
    elif kind == "tiny":
        xy = rng.uniform(0.0, 1.0, (K, 2)) * np.array([W - 1, H - 1])
        wh = rng.uniform(0.0, 2.0, (K, 2))
    else:
        xy = rng.uniform(-0.1, 1.0, (K, 2)) * np.array([W, H])
        wh = np.exp(rng.uniform(np.log(0.5), np.log(max(H, W)), (K, 2)))
    boxes = np.concatenate([xy, xy + wh], 1)
    if kind == "boxes" and K >= 6:
        boxes[0] = [-3.0 * W, -2.0 * H, -1.5 * W, -1.2 * H]
        boxes[1] = [1.3 * W, 1.1 * H, 2.0 * W, 3.0 * H]
        boxes[2] = [0.3, 0.2, 0.5, 0.6]
        boxes[3] = [2.0, 3.0, 2.0, 3.0]
        boxes[4] = [0.0, 0.0, W, H]
        boxes[5] = [-1.0, -1.0, W + 1.0, H + 1.0]
    rois = np.concatenate([b[:, None], boxes / spatial_scale], 1).astype(np.float32).astype(rois_dtype)
    return np.ascontiguousarray(x), np.ascontiguousarray(rois)


def _as_array(raw, dtype, shape):
    """A kernel output handed to a custom validator (raw bytes) as an array."""
    return np.frombuffer(np.asarray(raw).tobytes(), dtype=dtype).reshape(shape)


def _roi_align_comparator(inputs, spatial_scale, PH, PW, S, aligned):
    """
    The output against torchvision's roi_align arithmetic in float64 on the same (16-bit rounded) values: the error
    may not exceed twice that of the same arithmetic in float32 (torchvision's CPU kernel), nor the dtype's tolerance
    relative to max(1, max |reference|).
    """

    def comparator(golden, output_tensors):
        x = torch.from_numpy(inputs["input"].astype(np.float64))
        r = torch.from_numpy(inputs["rois"].astype(np.float64))
        dtype = inputs["dtype"]
        ref = roi_align_torch_math(x, r, spatial_scale, PH, PW, S, aligned).numpy()
        r32 = roi_align_torch_math(x.float(), r.float(), spatial_scale, PH, PW, S, aligned).double().numpy()
        err32 = float(np.abs(r32 - ref).max())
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
ROI_ALIGN_PARAM_NAMES = "batch, channels, height, width, n_rois, pooled_height, pooled_width, sampling_ratio, spatial_scale, aligned, kind, dtype, rois_dtype, lnc"
ROI_ALIGN_PARAMS = [
    # detector box heads (256 FPN channels, 7 x 7 bins of 2 x 2 samples), both box conventions, LNC 1 and 2
    (2, 256, 25, 34, 300, 7, 7, 2, 1 / 32, False, "boxes", _F32, _F32, 1),
    (2, 256, 50, 68, 512, 7, 7, 2, 1 / 16, True, "boxes", _F32, _F32, 2),
    # a mask head (14 x 14 bins: the output staged in parts), boxes far outside, tiny boxes
    (1, 64, 40, 40, 100, 14, 14, 2, 1 / 4, True, "boxes", _F32, _F32, 1),
    (2, 32, 20, 24, 160, 7, 7, 2, 1 / 8, False, "far", _F32, _F32, 1),
    (1, 16, 24, 30, 140, 5, 6, 2, 1.0, True, "tiny", _F32, _F32, 2),
    pytest.param(1, 16, 24, 30, 140, 5, 6, 2, 1.0, True, "tiny", _F32, _F32, 1, id="tiny_boxes"),
    # other sampling ratios and output sizes
    pytest.param(1, 32, 16, 20, 64, 3, 4, 1, 0.5, False, "boxes", _F32, _F32, 1, marks=pytest.mark.fast),
    (2, 8, 13, 17, 130, 4, 3, 1, 0.25, True, "boxes", _F32, _F32, 1),
    (1, 4, 30, 32, 20, 2, 2, 4, 0.25, True, "boxes", _F32, _F32, 1),
    (1, 4, 9, 11, 40, 2, 2, 4, 1.0, False, "boxes", _F32, _F32, 2),
    # fewer regions than partitions; one past a group (the last group overlaps); more groups than are unrolled
    (2, 12, 15, 15, 5, 7, 7, 2, 0.5, False, "boxes", _F32, _F32, 1),
    (1, 24, 18, 22, 129, 7, 7, 2, 1 / 2, True, "boxes", _F32, _F32, 2),
    pytest.param(1, 24, 18, 22, 129, 7, 7, 2, 1 / 2, True, "boxes", _F32, _F32, 1, id="boxes_129"),
    (2, 32, 30, 30, 700, 7, 7, 2, 1 / 8, False, "boxes", _F32, _F32, 1),
    (2, 32, 30, 30, 1300, 7, 7, 2, 1 / 8, True, "boxes", _F32, _F32, 2),
    # wide and odd channel counts (blocks of 128 channels: partial ones), one channel
    (1, 300, 12, 14, 64, 7, 7, 2, 0.5, False, "boxes", _F32, _F32, 1),
    (2, 1, 21, 23, 90, 7, 7, 2, 1.0, True, "boxes", _F32, _F32, 1),
    # builds: images of fewer pixels than a build unit, of more units than are unrolled, with a partial last unit
    (1, 8, 4, 5, 30, 2, 2, 2, 1.0, False, "boxes", _F32, _F32, 1),
    (2, 16, 100, 101, 64, 7, 7, 2, 1 / 4, True, "boxes", _F32, _F32, 1),
    (1, 16, 100, 101, 64, 7, 7, 2, 1 / 4, False, "boxes", _F32, _F32, 2),
    # 16-bit inputs, with float32 or 16-bit regions
    pytest.param(2, 256, 25, 34, 200, 7, 7, 2, 1 / 32, False, "boxes", _BF16, _F32, 1, marks=pytest.mark.fast),
    (1, 64, 20, 20, 100, 7, 7, 2, 1.0, True, "boxes", _F16, _F16, 2),
    (1, 32, 16, 16, 64, 14, 14, 2, 1.0, False, "boxes", _BF16, _BF16, 1),
    # edges of the shape range: a 1 x 1 input, single rows and columns
    (1, 3, 1, 1, 8, 2, 2, 2, 1.0, False, "boxes", _F32, _F32, 1),
    pytest.param(2, 3, 1, 9, 20, 3, 3, 2, 1.0, True, "boxes", _F32, _F32, 1, marks=pytest.mark.fast),
    (2, 3, 7, 1, 20, 3, 3, 2, 1.0, False, "boxes", _F32, _F32, 1),
]

# Calls the kernel rejects while tracing: (..., expected error message fragment).
ROI_ALIGN_VALIDATION_ERROR_PARAMS = [
    pytest.param(1, 8, 8, 8, 4, 2, 2, 0, 1.0, False, "boxes", _F32, _F32, 1, "sampling_ratio must be one of", marks=pytest.mark.fast),
    (1, 8, 8, 8, 4, 2, 2, 3, 1.0, False, "boxes", _F32, _F32, 1, "sampling_ratio must be one of"),
    (1, 8, 8, 8, 4, 2, 2, 8, 1.0, False, "boxes", _F32, _F32, 1, "sampling_ratio must be one of"),
    (1, 8, 8, 8, 4, 2, 2, 2, 1.0, False, "boxes", _F32, _BF16, 1, "must be float32 or the input's dtype"),
    (1, 1, 4100, 4100, 4, 2, 2, 2, 1.0, False, "boxes", _F32, _F32, 1, "past fp32 index arithmetic"),
    (1, 128, 8, 8, 4, 64, 64, 2, 1.0, False, "boxes", _F32, _F32, 1, "do not fit in SBUF"),
]

# A small valid call, for the target check (the arguments of _run after the platform).
_TARGET_CHECK_CALL = (1, 8, 8, 8, 4, 2, 2, 2, 1.0, False, "boxes", _F32, _F32, 1)
# fmt: on


@pytest_test_metadata(name="RoiAlign")
@pytest_marks(["vision", "roi_align"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@pytest.mark.skipif(
    not _GRID_SAMPLE_NKI_SUPPORTED,
    reason="roi_align needs nki 0.7.0 or later (Neuron SDK 2.33): earlier releases reject its batched indirect DMA "
    "gathers",
)
@final
class TestRoiAlignKernel:
    """Test class for the RoI Align kernel using UnitTestFramework."""

    def _run(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        N: int,
        C: int,
        H: int,
        W: int,
        K: int,
        PH: int,
        PW: int,
        S: int,
        spatial_scale: float,
        aligned: bool,
        kind: str,
        dtype,
        rois_dtype,
        lnc: int,
    ) -> None:
        """Run a roi_align test against the fp64 reference."""
        inputs = {}

        def input_generator(test_config):
            x, r = generate_roi_align_inputs(
                N, C, H, W, K, spatial_scale, kind, dtype, rois_dtype, seed=N * 131 + C * 17 + H * 7 + K
            )
            inputs.update(input=x.astype(np.float32), rois=r.astype(np.float32), dtype=np.dtype(dtype))
            return {
                "input": x,
                "rois": r,
                "spatial_scale": spatial_scale,
                "pooled_height": PH,
                "pooled_width": PW,
                "sampling_ratio": S,
                "aligned": aligned,
            }

        def output_tensors(kernel_input):
            return {"output": np.zeros((K, C, PH, PW), dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=roi_align,
            torch_ref=torch_ref_wrapper(roi_align_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=_roi_align_comparator(inputs, spatial_scale, PH, PW, S, aligned),
        )

    @pytest.mark.parametrize(ROI_ALIGN_PARAM_NAMES, ROI_ALIGN_PARAMS)
    def test_roi_align(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        height: int,
        width: int,
        n_rois: int,
        pooled_height: int,
        pooled_width: int,
        sampling_ratio: int,
        spatial_scale: float,
        aligned: bool,
        kind: str,
        dtype,
        rois_dtype,
        lnc: int,
    ) -> None:
        """roi_align of detector box and mask heads, every box convention and sampling ratio, against fp64."""
        self._run(
            test_manager,
            platform_target,
            batch,
            channels,
            height,
            width,
            n_rois,
            pooled_height,
            pooled_width,
            sampling_ratio,
            spatial_scale,
            aligned,
            kind,
            dtype,
            rois_dtype,
            lnc,
        )

    @pytest.mark.parametrize(ROI_ALIGN_PARAM_NAMES + ", error_match", ROI_ALIGN_VALIDATION_ERROR_PARAMS)
    def test_roi_align_validation_errors(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        channels: int,
        height: int,
        width: int,
        n_rois: int,
        pooled_height: int,
        pooled_width: int,
        sampling_ratio: int,
        spatial_scale: float,
        aligned: bool,
        kind: str,
        dtype,
        rois_dtype,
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
                n_rois,
                pooled_height,
                pooled_width,
                sampling_ratio,
                spatial_scale,
                aligned,
                kind,
                dtype,
                rois_dtype,
                lnc,
            )

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=_SUPPORTED_PLATFORMS)
    def test_roi_align_rejects_other_targets(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """Targets other than trn2 and trn3 are rejected while tracing."""
        with pytest.raises(Exception, match="supports trn2 and trn3"):
            self._run(test_manager, platform_target, *_TARGET_CHECK_CALL)
