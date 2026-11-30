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

"""Tests for the interpolate kernel using UnitTestFramework."""

from typing import Any, final

import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
import torch.nn.functional as F
from nkilib.experimental.vision.interpolate import (
    interpolate,
    interpolate_backward,
    interpolate_backward_supported,
    interpolate_supported,
)
from nkilib.experimental.vision.interpolate_torch import (
    interpolate_backward_torch_ref,
    interpolate_torch_ref,
)

from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# Error allowed on top of torch's own fp32 error, relative to max(1, max |reference|): fp32 arithmetic, and the
# rounding of a 16-bit output (half an ulp is 2^-8 of the value for bfloat16, 2^-11 for float16).
_TOL = {np.dtype(np.float32): 1e-5, np.dtype(nl.bfloat16): 2.0**-7, np.dtype(nl.float16): 2.0**-10}
_DTYPE_NAMES = {np.dtype(np.float32): "float32", np.dtype(nl.bfloat16): "bfloat16", np.dtype(nl.float16): "float16"}


def _as_array(raw, dtype, shape):
    """A kernel output handed to a custom validator (raw bytes) as an array."""
    return np.frombuffer(np.asarray(raw).tobytes(), dtype=dtype).reshape(shape)


def _interpolate_comparator(inputs, kwargs):
    """
    The output against F.interpolate in float64 on the same (16-bit rounded) values: nearest modes must match
    exactly; linear modes may not exceed twice torch's own float32 error, nor the dtype's tolerance relative to
    max(1, max |reference|).
    """

    def comparator(golden, output_tensors):
        x = torch.from_numpy(inputs["input"].astype(np.float64))
        dtype = inputs["dtype"]
        ref = F.interpolate(x, **kwargs).numpy()
        err32 = float(np.abs(F.interpolate(x.float(), **kwargs).double().numpy() - ref).max())
        exact = kwargs["mode"] in ("nearest", "nearest-exact")
        bar = 0.0 if exact else max(2.0 * err32, _TOL[np.dtype(dtype)] * max(1.0, float(np.abs(ref).max())))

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


def _torch_out_shape(shape, kwargs):
    """F.interpolate's output shape, or the input shape for a call torch rejects (the kernel must reject it too)."""
    try:
        return tuple(F.interpolate(torch.zeros(shape, device="meta"), **kwargs).shape)
    except Exception:  # noqa: BLE001 -- any rejection
        return tuple(shape)


# The kernel rejects every target but trn2 while tracing.
_UNSUPPORTED_PLATFORMS = [platform for platform in Platforms if platform != Platforms.TRN2]


def _kw(mode, size=None, sf=None, ac=None, rsf=None, aa=False) -> dict[str, Any]:
    """F.interpolate keyword arguments (align_corners and antialias only when given)."""
    kw: dict[str, Any] = {"size": size, "scale_factor": sf, "mode": mode, "recompute_scale_factor": rsf}
    if ac is not None:
        kw["align_corners"] = ac
    if aa:
        kw["antialias"] = True
    return kw


# fmt: off
INTERPOLATE_PARAM_NAMES = "shape, kwargs, dtype, lnc"
INTERPOLATE_PARAMS = [
    # phase 1: nearest and bilinear (align_corners=False), integer up- and down-scales, every dtype, LNC 1 and 2
    pytest.param((1, 4, 9, 13), _kw("nearest", sf=2.0), nl.float32, 1, marks=pytest.mark.fast),
    ((1, 64, 18, 32), _kw("nearest", sf=2.0), nl.bfloat16, 2),
    ((2, 5, 7, 11), _kw("nearest", sf=3.0), nl.float16, 1),
    ((1, 3, 16, 24), _kw("nearest", sf=4.0), nl.float32, 2),
    ((1, 2, 5, 9), _kw("nearest", sf=8.0), nl.float32, 1),
    ((1, 6, 32, 48), _kw("nearest", sf=0.5), nl.float32, 1),
    ((1, 6, 33, 48), _kw("nearest", sf=1.0 / 3.0), nl.bfloat16, 2),
    pytest.param((1, 8, 17, 23), _kw("bilinear", sf=2.0, ac=False), nl.float32, 1, marks=pytest.mark.fast),
    ((1, 8, 17, 23), _kw("bilinear", sf=2.0, ac=False), nl.bfloat16, 2),
    ((1, 8, 17, 23), _kw("bilinear", sf=2.0, ac=False), nl.float16, 1),
    ((2, 3, 21, 19), _kw("bilinear", sf=3.0, ac=False), nl.float32, 2),
    pytest.param((1, 4, 16, 20), _kw("bilinear", sf=4.0, ac=False), nl.bfloat16, 1, marks=pytest.mark.fast),
    ((1, 2, 27, 48), _kw("bilinear", sf=8.0, ac=False), nl.float32, 2),
    ((1, 2, 27, 48), _kw("bilinear", sf=8.0, ac=False), nl.float16, 1),
    pytest.param((1, 3, 64, 96), _kw("bilinear", sf=0.5, ac=False), nl.float32, 1, marks=pytest.mark.fast),
    ((1, 3, 63, 96), _kw("bilinear", sf=1.0 / 3.0, ac=False), nl.float32, 2),
    ((1, 3, 64, 96), _kw("bilinear", sf=0.25, ac=False), nl.bfloat16, 1),
    # a size instead of a scale factor (other coordinates), and recompute_scale_factor
    ((1, 5, 20, 30), _kw("bilinear", size=(40, 60), ac=False), nl.float32, 1),
    ((1, 5, 20, 30), _kw("nearest", size=(10, 15)), nl.float32, 2),
    ((1, 5, 20, 30), _kw("bilinear", sf=2.0, ac=False, rsf=True), nl.float32, 1),
    # sizes of 1 and 2, odd sizes, per-axis scales and identity axes
    ((1, 2, 1, 1), _kw("bilinear", sf=2.0, ac=False), nl.float32, 1),
    ((1, 3, 2, 1), _kw("bilinear", size=(1, 3), ac=False), nl.float32, 1),
    ((1, 3, 1, 2), _kw("nearest", sf=(2.0, 3.0)), nl.float32, 2),
    ((3, 1, 33, 31), _kw("bilinear", sf=(1.0, 2.0), ac=False), nl.float32, 1),
    ((3, 1, 33, 31), _kw("bilinear", sf=(2.0, 1.0), ac=False), nl.bfloat16, 2),
    ((1, 4, 8, 8), _kw("bilinear", size=(8, 8), ac=False), nl.float32, 1),
    # rows that are not a multiple of 128 (several tile layouts), many channels, W wider than one SBUF chunk
    ((1, 3, 135, 240), _kw("bilinear", sf=2.0, ac=False), nl.float32, 1),
    ((1, 130, 9, 10), _kw("bilinear", sf=2.0, ac=False), nl.float32, 2),
    ((1, 1024, 8, 8), _kw("bilinear", sf=2.0, ac=False), nl.float32, 1),
    ((2, 640, 16, 16), _kw("nearest", sf=2.0), nl.bfloat16, 2),
    ((1, 2, 6, 8192), _kw("bilinear", sf=2.0, ac=False), nl.float32, 1),
    ((1, 1, 4, 16000), _kw("nearest", sf=2.0), nl.float16, 2),
    # phase 2 calls that plan as periods: rational scales, sizes, align_corners=True, nearest-exact, 3-D linear
    ((1, 4, 20, 30), _kw("bilinear", sf=1.5, ac=False), nl.float32, 1),
    ((1, 4, 36, 30), _kw("bilinear", sf=2.0 / 3.0, ac=False), nl.float32, 2),
    ((1, 4, 20, 32), _kw("bilinear", sf=2.25, ac=False), nl.float32, 1),
    ((1, 3, 108, 192), _kw("bilinear", size=(72, 128), ac=False), nl.bfloat16, 1),
    ((1, 4, 17, 33), _kw("bilinear", size=(33, 65), ac=True), nl.float32, 2),
    ((1, 4, 20, 30), _kw("nearest-exact", sf=2.0), nl.float32, 1),
    ((1, 4, 20, 30), _kw("nearest-exact", sf=0.5), nl.float32, 1),
    pytest.param((2, 3, 50), _kw("linear", sf=2.0, ac=False), nl.float32, 1, marks=pytest.mark.fast),
    ((2, 3, 50), _kw("nearest", size=25), nl.float32, 2),
    # the benchmark shapes
    ((1, 512, 72, 128), _kw("nearest", sf=2.0), nl.float32, 1),
    ((1, 1280, 32, 32), _kw("nearest", sf=2.0), nl.float32, 2),
    ((1, 256, 64, 64), _kw("bilinear", sf=2.0, ac=False), nl.float32, 1),
    ((1, 256, 64, 64), _kw("bilinear", sf=4.0, ac=False), nl.float32, 2),
    ((1, 256, 64, 64), _kw("bilinear", sf=8.0, ac=False), nl.float32, 1),
    ((1, 2, 270, 480), _kw("bilinear", sf=2.0, ac=False), nl.float32, 2),
    ((1, 2, 270, 480), _kw("bilinear", sf=4.0, ac=False), nl.bfloat16, 1),
    ((1, 2, 270, 480), _kw("bilinear", sf=8.0, ac=False), nl.float32, 2),
    ((1, 3, 2160, 3840), _kw("bilinear", sf=0.5, ac=False), nl.float32, 1),
    ((1, 3, 1080, 1920), _kw("bilinear", size=(720, 1280), ac=False), nl.float32, 2),
    # area: integer down-scales (polyphase, one output of d taps) and adaptive windows
    ((1, 8, 64, 96), _kw("area", sf=0.5), nl.float32, 1),
    ((1, 8, 63, 96), _kw("area", sf=1.0 / 3.0), nl.bfloat16, 2),
    ((2, 3, 40), _kw("area", size=10), nl.float32, 1),
    # the banded Tensor Engine path (an axis without a short period): the two benchmark calls, several H and W
    # chunks, down-scales, align_corners=True, nearest, nearest-exact and area, 16-bit inputs, LNC 2, 3-D input
    ((1, 64, 37, 50), _kw("bilinear", size=(100, 133), ac=False), nl.float32, 1),
    ((1, 64, 37, 50), _kw("bilinear", size=(100, 133), ac=False), nl.bfloat16, 2),
    ((1, 256, 64, 64), _kw("bilinear", size=(128, 128), ac=True), nl.float32, 1),
    ((1, 256, 64, 64), _kw("bilinear", size=(128, 128), ac=True), nl.float16, 2),
    ((1, 2, 300, 500), _kw("bilinear", size=(217, 1333), ac=False), nl.float32, 2),
    ((1, 2, 300, 500), _kw("bilinear", size=(131, 177), ac=True), nl.float32, 1),
    ((2, 3, 40, 60), _kw("nearest", size=(37, 59)), nl.float32, 1),
    ((1, 3, 45, 70), _kw("nearest-exact", size=(100, 31)), nl.bfloat16, 1),
    ((1, 3, 200, 300), _kw("area", size=(37, 129)), nl.float32, 2),
    ((2, 3, 50), _kw("linear", size=37, ac=False), nl.float32, 1),
    ((1, 1, 1, 1), _kw("bilinear", size=(3, 5), ac=True), nl.float32, 1),
    # bicubic (four taps, A = -0.75, no clamp of the source at 0): integer and rational scales on the polyphase path,
    # sizes and align_corners=True on the banded path, every dtype, LNC 1 and 2
    pytest.param((1, 8, 17, 23), _kw("bicubic", sf=2.0, ac=False), nl.float32, 1, marks=pytest.mark.fast),
    ((1, 8, 17, 23), _kw("bicubic", sf=4.0, ac=False), nl.bfloat16, 2),
    ((1, 4, 20, 30), _kw("bicubic", sf=1.5, ac=False), nl.float16, 1),
    ((1, 3, 64, 96), _kw("bicubic", sf=0.5, ac=False), nl.float32, 2),
    ((1, 3, 135, 240), _kw("bicubic", sf=2.0, ac=False), nl.float32, 1),
    ((1, 64, 37, 50), _kw("bicubic", size=(100, 133), ac=False), nl.float32, 1),
    ((1, 16, 64, 64), _kw("bicubic", size=(128, 128), ac=True), nl.bfloat16, 2),
    ((1, 2, 5, 3), _kw("bicubic", sf=(2.0, 1.01), ac=False), nl.float32, 1),
    # 5-D: an (H, W) stage and a D stage through an fp32 intermediate (a core barrier between them at LNC 2), in
    # either order, identity stages dropped, banded stages, every dtype
    pytest.param((1, 2, 4, 6, 8), _kw("trilinear", sf=2.0, ac=False), nl.float32, 1, marks=pytest.mark.fast),
    ((1, 8, 8, 16, 16), _kw("trilinear", sf=2.0, ac=False), nl.float32, 2),
    ((1, 4, 16, 12, 10), _kw("trilinear", sf=(0.5, 2.0, 2.0), ac=False), nl.bfloat16, 2),
    ((2, 3, 5, 7, 9), _kw("trilinear", size=(5, 14, 18), ac=False), nl.float32, 1),
    ((1, 2, 6, 8, 8), _kw("trilinear", size=(12, 8, 8), ac=True), nl.float16, 1),
    ((1, 2, 7, 9, 11), _kw("trilinear", size=(10, 13, 17), ac=False), nl.float32, 2),
    ((1, 3, 4, 6, 8), _kw("nearest", sf=2.0), nl.float32, 1),
    ((1, 3, 8, 12, 16), _kw("area", sf=0.5), nl.bfloat16, 1),
    ((1, 3, 9, 13, 10), _kw("area", size=(4, 5, 7)), nl.float32, 2),
    # the small-plane path (input planes of at most 128 elements against the whole-plane operator): several plane
    # tiles, a partial tile, 16-bit input, LNC 2, 3-D input, more than one output chunk
    ((1, 300, 8, 8), _kw("bicubic", sf=3.0, ac=False), nl.bfloat16, 2),
    ((1, 512, 6, 10), _kw("bilinear", sf=2.0, ac=False), nl.float32, 1),
    ((2, 1024, 40), _kw("linear", size=100, ac=False), nl.float16, 2),
    # antialias: down-scales (banded: each window renormalized at the edges), an up-scale (polyphase), small planes,
    # bicubic, align_corners=True, every dtype, LNC 1 and 2
    pytest.param((1, 3, 64, 96), _kw("bilinear", sf=0.5, ac=False, aa=True), nl.float32, 1, marks=pytest.mark.fast),
    ((1, 3, 1080, 1920), _kw("bilinear", size=(224, 224), ac=False, aa=True), nl.float32, 2),
    ((1, 3, 1080, 1920), _kw("bicubic", size=(224, 224), ac=False, aa=True), nl.bfloat16, 1),
    ((1, 64, 64, 64), _kw("bilinear", sf=0.25, ac=False, aa=True), nl.float16, 2),
    ((1, 3, 100, 150), _kw("bicubic", size=(37, 59), ac=True, aa=True), nl.float32, 1),
    ((1, 8, 33, 47), _kw("bilinear", sf=2.0, ac=False, aa=True), nl.float32, 2),
    ((1, 300, 8, 8), _kw("bilinear", size=(3, 5), ac=False, aa=True), nl.float32, 1),
    # lanczos (antialias only): down-scales (banded), an up-scale (polyphase), small planes, every dtype, LNC 1 and 2
    ((1, 3, 64, 96), _kw("lanczos", sf=0.5, aa=True), nl.float32, 1),
    ((1, 3, 1080, 1920), _kw("lanczos", size=(224, 224), ac=False, aa=True), nl.float32, 2),
    ((1, 3, 1080, 1920), _kw("lanczos", size=(224, 224), aa=True), nl.bfloat16, 1),
    ((1, 64, 64, 64), _kw("lanczos", sf=0.25, aa=True), nl.float16, 2),
    ((1, 8, 33, 47), _kw("lanczos", sf=2.0, aa=True), nl.float32, 2),
    ((1, 300, 8, 8), _kw("lanczos", size=(3, 5), aa=True), nl.float32, 1),
    # LNC 2 with fewer steps than programs, so program 1 has none: one step on the banded path (3-D, 4-D, bfloat16,
    # antialias) and the polyphase path; 5-D calls whose first stage, which writes the intermediate, has one step, so
    # program 1 skips that stage's work but makes its shared constants
    ((1, 1, 24), _kw("nearest", size=40), nl.float32, 2),
    ((1, 1, 37), _kw("linear", size=4, ac=False), nl.float32, 2),
    ((1, 1, 13, 13), _kw("bilinear", size=(40, 7), ac=False), nl.bfloat16, 2),
    ((1, 1, 13, 13), _kw("bilinear", size=(7, 7), ac=False, aa=True), nl.float32, 2),
    ((1, 64, 20, 24), _kw("area", size=(7, 7)), nl.float32, 2),
    ((1, 1, 4, 8, 8), _kw("trilinear", size=(6, 12, 12), ac=False), nl.float32, 2),
    ((1, 1, 1, 3, 8), _kw("trilinear", sf=2.5, ac=False), nl.bfloat16, 2),
    ((1, 1, 3, 8, 2), _kw("nearest-exact", size=(25, 25, 16)), nl.float32, 2),
]

# Calls the kernel rejects while tracing: (..., expected error message fragment).
INTERPOLATE_REJECT_PARAMS = [
    pytest.param((1, 3, 300, 300), _kw("area", size=(2, 2)), nl.float32, 1, "more than 128",
                 marks=pytest.mark.fast),
    ((1, 3, 8), _kw("bicubic", sf=2.0, ac=False), nl.float32, 1, "bicubic needs 4-D input"),
    ((1, 3, 8, 8), _kw("nearest", sf=2.0, ac=False), nl.float32, 1, "align_corners can only be set"),
    ((1, 3, 8, 8), _kw("trilinear", sf=2.0, ac=False), nl.float32, 1, "trilinear needs 5-D input"),
    ((1, 3, 8, 8), _kw("nearest", size=(4, 4), rsf=True), nl.float32, 1, "recompute_scale_factor"),
    ((1, 3, 8, 8), _kw("lanczos", sf=0.5), nl.float32, 1, "lanczos needs antialias=True"),
    ((1, 3, 8, 8), _kw("lanczos", sf=0.5, ac=True, aa=True), nl.float32, 1, "lanczos does not support align_corners"),
]
# fmt: on


@pytest_test_metadata(name="Interpolate")
@pytest_marks(["vision", "interpolate"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@final
class TestInterpolateKernel:
    """Test class for the interpolate kernel using UnitTestFramework."""

    def _run_interpolate(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        shape: tuple,
        kwargs: dict,
        dtype,
        lnc: int,
        antialias: bool = False,
    ) -> None:
        """Run an interpolate test against the fp64 torch reference."""
        inputs = {}
        ref_kw = dict(kwargs)
        out_shape = _torch_out_shape(shape, ref_kw)

        def input_generator(test_config):
            rng = np.random.default_rng(int(np.prod(shape)) % 9973)
            x = rng.standard_normal(shape).astype(np.float32).astype(dtype)
            inputs.update(input=x.astype(np.float32), dtype=np.dtype(dtype))
            return {
                "input": x,
                "size": kwargs.get("size"),
                "scale_factor": kwargs.get("scale_factor"),
                "mode": kwargs["mode"],
                "align_corners": kwargs.get("align_corners"),
                "recompute_scale_factor": kwargs.get("recompute_scale_factor"),
                "antialias": antialias or kwargs.get("antialias", False),
            }

        def output_tensors(kernel_input):
            return {"output": np.zeros(out_shape, dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=interpolate,
            torch_ref=torch_ref_wrapper(interpolate_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=_interpolate_comparator(inputs, ref_kw),
        )

    @pytest.mark.parametrize(INTERPOLATE_PARAM_NAMES, INTERPOLATE_PARAMS)
    def test_interpolate(
        self, test_manager: Orchestrator, platform_target: Platforms, shape: tuple, kwargs: dict, dtype, lnc: int
    ) -> None:
        """interpolate of every mode, scale and size class against the fp64 reference; the call must be supported."""
        ok, reason = interpolate_supported(shape, dtype=_DTYPE_NAMES[np.dtype(dtype)], lnc=lnc, **kwargs)
        assert ok, reason
        self._run_interpolate(test_manager, platform_target, shape, kwargs, dtype, lnc)

    @pytest.mark.parametrize(INTERPOLATE_PARAM_NAMES + ", error_match", INTERPOLATE_REJECT_PARAMS)
    def test_interpolate_rejects(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        shape: tuple,
        kwargs: dict,
        dtype,
        lnc: int,
        error_match: str,
    ) -> None:
        """
        Calls the kernel does not support are rejected while tracing, with the reason interpolate_supported gives.
        The kernel_assert fires during tracing, which the test framework re-raises wrapped in a
        CompilationException, so this matches on the message.
        """
        ok, reason = interpolate_supported(shape, dtype=_DTYPE_NAMES[np.dtype(dtype)], lnc=lnc, **kwargs)
        assert not ok and error_match in reason, reason
        with pytest.raises(Exception, match=error_match):
            self._run_interpolate(test_manager, platform_target, shape, kwargs, dtype, lnc)

    @pytest.mark.fast
    def test_interpolate_rejects_antialias(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """antialias=True with a mode other than bilinear, bicubic and lanczos is rejected while tracing."""
        with pytest.raises(Exception, match="antialias=True needs mode bilinear, bicubic or lanczos"):
            self._run_interpolate(test_manager, platform_target, (1, 3, 8, 8), _kw("area", sf=0.5), nl.float32, 1, True)

    @pytest.mark.fast
    @pytest.mark.platforms(exclude=[Platforms.TRN2])
    def test_interpolate_rejects_other_targets(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """The kernel is validated on trn2 only; any other target is rejected while tracing."""
        with pytest.raises(Exception, match="supports trn2"):
            self._run_interpolate(test_manager, platform_target, (1, 3, 8, 8), _kw("nearest", sf=2.0), nl.float32, 1)


def _torch_grad(shape, kwargs, grad: np.ndarray, dtype) -> np.ndarray:
    """F.interpolate's input gradient by autograd for grad_output grad, computed in dtype."""
    x = torch.zeros(shape, dtype=dtype, requires_grad=True)
    F.interpolate(x, **kwargs).backward(torch.from_numpy(grad).to(dtype))
    assert x.grad is not None
    return x.grad.double().numpy()


def _backward_comparator(inputs, shape, kwargs):
    """grad_input against autograd in float64 on the same (16-bit rounded) values: the error may not exceed twice
    torch's own float32 error, nor the dtype's tolerance relative to max(1, max |reference|)."""

    def comparator(golden, output_tensors):
        grad = inputs["grad_output"]
        dtype = inputs["dtype"]
        ref = _torch_grad(shape, kwargs, grad, torch.float64)
        err32 = float(np.abs(_torch_grad(shape, kwargs, grad, torch.float32) - ref).max())
        bar = max(2.0 * err32, _TOL[np.dtype(dtype)] * max(1.0, float(np.abs(ref).max())))

        class _Out(CustomValidator):
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                out = _as_array(inference_output, dtype, ref.shape).astype(np.float64)
                finite = bool(np.isfinite(out).all())
                err = float(np.abs(out - ref).max())
                self._print_with_log(
                    f"grad_input: max |out - ref| = {err:.3e} (bar {bar:.3e}, torch fp32 {err32:.3e}), "
                    f"finite = {finite}"
                )
                return finite and err <= bar

        return {
            "grad_input": CustomValidatorWithOutputTensorData(
                validator=_Out, output_ndarray=output_tensors["grad_input"]
            )
        }

    return comparator


# fmt: off
# (forward input shape, keyword arguments, dtype, lnc): backward of up- and down-scales, sizes, every mode, every dtype
INTERPOLATE_BACKWARD_PARAMS = [
    ((1, 8, 16, 20), _kw("bilinear", sf=2.0, ac=False), nl.float32, 1),
    ((1, 256, 64, 64), _kw("bilinear", sf=2.0, ac=False), nl.float32, 2),
    ((1, 4, 16, 20), _kw("bilinear", sf=8.0, ac=False), nl.bfloat16, 1),
    ((1, 3, 64, 96), _kw("bilinear", sf=0.5, ac=False), nl.float32, 1),
    pytest.param((1, 64, 37, 50), _kw("bilinear", size=(100, 133), ac=False), nl.float32, 1, marks=pytest.mark.fast),
    ((1, 64, 64, 64), _kw("bilinear", size=(128, 128), ac=True), nl.float16, 2),
    ((1, 2, 300, 500), _kw("bilinear", size=(217, 1333), ac=False), nl.float32, 2),
    ((2, 3, 9, 11), _kw("nearest", sf=3.0), nl.float32, 1),
    pytest.param((1, 4, 32, 48), _kw("nearest", sf=0.5), nl.float32, 1, id="nearest_downscale"),
    pytest.param((1, 2, 3, 8), _kw("bilinear", sf=0.6, ac=False), nl.float32, 1, id="axis_shorter_than_period"),
    ((1, 512, 72, 128), _kw("nearest", sf=2.0), nl.bfloat16, 2),
    ((2, 3, 40, 60), _kw("nearest-exact", size=(37, 59)), nl.float32, 1),
    ((1, 3, 17, 23), _kw("bicubic", sf=2.0, ac=False), nl.float32, 1),
    ((1, 3, 200, 300), _kw("area", size=(37, 129)), nl.float32, 2),
    ((2, 3, 50), _kw("linear", size=37, ac=False), nl.float32, 1),
    # the polyphase path of transposed periods: up- and down-scales, 3-D, 16-bit, LNC 2
    ((2, 64, 12, 20), _kw("nearest", sf=2.0), nl.float32, 2),
    ((1, 3, 135, 240), _kw("bilinear", sf=2.0, ac=False), nl.bfloat16, 1),
    ((1, 16, 108, 192), _kw("bilinear", size=(72, 128), ac=False), nl.float32, 2),
    ((1, 3, 198, 288), _kw("bicubic", size=(132, 192), ac=False), nl.float16, 1),
    ((1, 8, 32, 48), _kw("area", sf=0.5), nl.float32, 1),
    ((2, 3, 64), _kw("linear", sf=2.0, ac=False), nl.float32, 2),
    pytest.param((2, 3, 64), _kw("linear", sf=2.0, ac=False), nl.float32, 1, id="linear_3d_polyphase"),
    # the small-plane path: an adaptive area pool's backward (gradient planes of 7 x 7)
    pytest.param((1, 512, 37, 50), _kw("area", size=(7, 7)), nl.float32, 1, marks=pytest.mark.fast),
    ((2, 100, 20, 24), _kw("area", size=(7, 7)), nl.bfloat16, 2),
    pytest.param((2, 100, 20, 24), _kw("area", size=(7, 7)), nl.bfloat16, 1, id="small_plane_bf16"),
    # 5-D: the forward stages in reverse, each as its backward, through the fp32 intermediate (a core barrier at LNC 2)
    pytest.param((1, 2, 4, 6, 8), _kw("trilinear", sf=2.0, ac=False), nl.float32, 1, marks=pytest.mark.fast),
    ((1, 8, 8, 16, 16), _kw("trilinear", sf=2.0, ac=False), nl.float32, 2),
    ((1, 4, 16, 12, 10), _kw("trilinear", sf=(0.5, 2.0, 2.0), ac=False), nl.bfloat16, 2),
    ((2, 3, 7, 9, 11), _kw("trilinear", size=(10, 13, 17), ac=False), nl.float32, 1),
    ((1, 2, 6, 8, 8), _kw("trilinear", size=(12, 8, 8), ac=True), nl.float16, 1),
    ((1, 3, 4, 6, 8), _kw("nearest", sf=2.0), nl.float32, 2),
    pytest.param((1, 3, 4, 6, 8), _kw("nearest", sf=2.0), nl.float32, 1, id="nearest_5d"),
    ((1, 3, 9, 13, 10), _kw("area", size=(4, 5, 7)), nl.float32, 1),
    # antialias
    ((1, 3, 64, 96), _kw("bilinear", sf=0.5, ac=False, aa=True), nl.float32, 1),
    ((1, 3, 1080, 1920), _kw("bicubic", size=(224, 224), ac=False, aa=True), nl.float32, 2),
    pytest.param((1, 3, 1080, 1920), _kw("bicubic", size=(224, 224), ac=False, aa=True), nl.float32, 1, id="bicubic_aa_1080p_to_224"),
    ((1, 8, 33, 47), _kw("bilinear", sf=2.0, ac=False, aa=True), nl.bfloat16, 1),
    # lanczos
    pytest.param((1, 3, 64, 96), _kw("lanczos", sf=0.5, aa=True), nl.float32, 1, marks=pytest.mark.fast),
    ((1, 3, 1080, 1920), _kw("lanczos", size=(224, 224), aa=True), nl.float32, 2),
    pytest.param((1, 3, 1080, 1920), _kw("lanczos", size=(224, 224), aa=True), nl.float32, 1, id="lanczos_1080p_to_224"),
    ((1, 8, 33, 47), _kw("lanczos", sf=2.0, aa=True), nl.bfloat16, 1),
    # LNC 2 with fewer steps than programs: one step on the banded and small-plane paths, and a 5-D call of one step
    # per stage
    ((1, 1, 13, 13), _kw("bilinear", size=(40, 7), ac=False), nl.float32, 2),
    ((1, 100, 20, 24), _kw("area", size=(7, 7)), nl.float32, 2),
    ((1, 1, 1, 8, 8), _kw("trilinear", size=(2, 10, 11), ac=False), nl.float32, 2),
]
# fmt: on


@pytest_marks(["vision", "interpolate"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@final
class TestInterpolateBackwardKernel:
    """Test class for the interpolate backward kernel using UnitTestFramework."""

    @pytest.mark.parametrize(INTERPOLATE_PARAM_NAMES, INTERPOLATE_BACKWARD_PARAMS)
    def test_interpolate_backward(
        self, test_manager: Orchestrator, platform_target: Platforms, shape: tuple, kwargs: dict, dtype, lnc: int
    ) -> None:
        """grad_input of interpolate against autograd in float64; the call must be supported."""
        ok, reason = interpolate_backward_supported(shape, dtype=_DTYPE_NAMES[np.dtype(dtype)], lnc=lnc, **kwargs)
        assert ok, reason
        out_shape = _torch_out_shape(shape, kwargs)
        inputs = {}

        def input_generator(test_config):
            rng = np.random.default_rng(int(np.prod(out_shape)) % 9973)
            grad = rng.standard_normal(out_shape).astype(np.float32).astype(dtype)
            inputs.update(grad_output=grad.astype(np.float32), dtype=np.dtype(dtype))
            return {
                "grad_output": grad,
                "input_size": tuple(shape),
                "size": kwargs.get("size"),
                "scale_factor": kwargs.get("scale_factor"),
                "mode": kwargs["mode"],
                "align_corners": kwargs.get("align_corners"),
                "recompute_scale_factor": kwargs.get("recompute_scale_factor"),
                "antialias": kwargs.get("antialias", False),
            }

        def output_tensors(kernel_input):
            return {"grad_input": np.zeros(shape, dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=interpolate_backward,
            torch_ref=torch_ref_wrapper(interpolate_backward_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=_backward_comparator(inputs, shape, kwargs),
        )


_ACT_REF = {
    "none": lambda t: t,
    "relu": torch.relu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "silu": F.silu,
    "gelu": F.gelu,
}


def _fused_ref(x: np.ndarray, kwargs: dict, epi: dict, bias, out, dt) -> np.ndarray:
    """F.interpolate then activation(out_scale * resized + bias[c]) in torch dtype dt, into out's channel slice."""
    res = F.interpolate(torch.from_numpy(x).to(dt), **kwargs) * epi["out_scale"]
    if bias is not None:
        res = res + torch.from_numpy(bias).to(dt).reshape((1, -1) + (1,) * (res.dim() - 2))
    res = _ACT_REF[epi["activation"]](res)
    if out is None:
        return res.double().numpy()
    full = torch.from_numpy(out).to(dt).clone()
    offset = epi["out_channel_offset"]
    full[:, offset : offset + res.shape[1]] = res
    return full.double().numpy()


def _fused_comparator(inputs, kwargs, epi, name):
    """
    The fused output (the whole out tensor with a slice) against the float64 reference on the same (16-bit rounded)
    values: exact for nearest without an epilogue to compute, else within twice torch's own float32 error or the
    dtype's tolerance relative to max(1, max |reference|).
    """

    def comparator(golden, output_tensors):
        dtype = inputs["dtype"]
        args = (inputs["input"], kwargs, epi, inputs["bias"], inputs["out"])
        ref = _fused_ref(*args, torch.float64)
        err32 = float(np.abs(_fused_ref(*args, torch.float32) - ref).max())
        compute = epi["out_scale"] != 1.0 or inputs["bias"] is not None or epi["activation"] != "none"
        exact = kwargs["mode"] in ("nearest", "nearest-exact") and not compute
        bar = 0.0 if exact else max(2.0 * err32, _TOL[np.dtype(dtype)] * max(1.0, float(np.abs(ref).max())))

        class _Out(CustomValidator):
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                out = _as_array(inference_output, dtype, ref.shape).astype(np.float64)
                finite = bool(np.isfinite(out).all())
                err = float(np.abs(out - ref).max())
                self._print_with_log(
                    f"{name}: max |out - ref| = {err:.3e} (bar {bar:.3e}, torch fp32 {err32:.3e}), finite = {finite}"
                )
                return finite and err <= bar

        return {name: CustomValidatorWithOutputTensorData(validator=_Out, output_ndarray=output_tensors[name])}

    return comparator


def _epi(out_scale=1.0, bias=False, activation="none", total=None, offset=0, bias_dtype=None) -> dict[str, Any]:
    """The fused epilogue and slice of a test: total output channels (None: no out tensor) and the first written."""
    return {
        "out_scale": out_scale,
        "bias": bias,
        "activation": activation,
        "total": total,
        "out_channel_offset": offset,
        "bias_dtype": bias_dtype,
    }


# fmt: off
# (shape, keyword arguments, dtype, lnc, epilogue): every path's epilogue and slice (block-major tiles whose channels
# wrap, plane-major tiles, a 16-bit output's rounding copy, nearest, identity axes, packed and unpacked banded planes,
# 3-D), every activation, a float32 bias of 16-bit input
INTERPOLATE_FUSED_PARAMS = [
    pytest.param((1, 130, 9, 10), _kw("bilinear", sf=2.0, ac=False), nl.float32, 2,
                 _epi(0.5, True, "relu"), marks=pytest.mark.fast),
    ((2, 3, 16, 24), _kw("nearest", sf=4.0), nl.bfloat16, 1, _epi(1.0, True, "silu")),
    ((1, 3, 135, 240), _kw("bilinear", sf=2.0, ac=False), nl.float32, 1, _epi(1.0, True, "gelu", 8, 2)),
    ((1, 8, 17, 23), _kw("bilinear", sf=2.0, ac=False), nl.bfloat16, 2, _epi(2.0, True, "none")),
    ((1, 8, 17, 23), _kw("bilinear", sf=2.0, ac=False), nl.float16, 1, _epi(1.0, True, "relu", bias_dtype=np.float32)),
    ((1, 64, 18, 32), _kw("nearest", sf=2.0), nl.float32, 1, _epi(0.25, False, "sigmoid")),
    ((1, 4, 8, 8), _kw("bilinear", size=(8, 8), ac=False), nl.float32, 1, _epi(1.0, True, "tanh")),
    pytest.param((2, 4, 8, 8), _kw("bilinear", size=(8, 8), ac=False), nl.float32, 2, _epi(total=10, offset=3),
                 marks=pytest.mark.fast),
    ((2, 5, 7, 11), _kw("nearest", sf=3.0), nl.float16, 1, _epi(total=12, offset=7)),
    ((2, 130, 9, 10), _kw("bilinear", sf=2.0, ac=False), nl.bfloat16, 2, _epi(1.0, True, "none", 133, 1)),
    pytest.param((1, 64, 37, 50), _kw("bilinear", size=(100, 133), ac=False), nl.float32, 1, _epi(1.5, True, "none"),
                 marks=pytest.mark.fast),
    ((2, 64, 37, 50), _kw("bilinear", size=(100, 133), ac=False), nl.bfloat16, 2, _epi(1.0, True, "relu", 70, 3)),
    ((1, 2, 300, 500), _kw("bilinear", size=(217, 1333), ac=False), nl.float32, 2, _epi(1.0, True, "silu", 5, 1)),
    ((1, 16, 64, 64), _kw("bilinear", size=(128, 128), ac=True), nl.float16, 1, _epi(0.5, False, "tanh")),
    ((2, 3, 50), _kw("linear", sf=2.0, ac=False), nl.float32, 1, _epi(1.0, True, "relu", 4, 1)),
    ((2, 3, 50), _kw("linear", size=37, ac=False), nl.float32, 2, _epi(-1.0, True, "sigmoid", 7, 4)),
    # the small-plane path: per-partition bias columns whose channels wrap, a slice across batches
    ((2, 1024, 4, 4), _kw("bilinear", sf=2.0, ac=False), nl.float32, 2, _epi(0.5, True, "gelu", 1030, 3)),
    ((1, 512, 6, 10), _kw("bilinear", sf=2.0, ac=False), nl.bfloat16, 1, _epi(1.0, True, "relu")),
]
# fmt: on


@pytest_marks(["vision", "interpolate"])
@pytest.mark.platforms(exclude=_UNSUPPORTED_PLATFORMS)
@final
class TestInterpolateFusedKernel:
    """Test class for interpolate's fused epilogue and output slice using UnitTestFramework."""

    @pytest.mark.parametrize(INTERPOLATE_PARAM_NAMES + ", epi", INTERPOLATE_FUSED_PARAMS)
    def test_interpolate_fused(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        shape: tuple,
        kwargs: dict,
        dtype,
        lnc: int,
        epi: dict,
    ) -> None:
        """
        interpolate with out_scale, a per-channel bias and an activation, written into a channel slice of a larger
        out tensor (whose other channels must stay as they were) against the float64 reference.
        """
        res_shape = _torch_out_shape(shape, kwargs)
        out_shape = None
        if epi["total"] is not None:
            out_shape = (res_shape[0], epi["total"]) + tuple(res_shape[2:])
        bias_shape = (shape[1],) if epi["bias"] else None
        ok, reason = interpolate_supported(
            shape,
            dtype=_DTYPE_NAMES[np.dtype(dtype)],
            lnc=lnc,
            out_scale=epi["out_scale"],
            bias_shape=bias_shape,
            activation=epi["activation"],
            out_shape=out_shape,
            out_channel_offset=epi["out_channel_offset"],
            **kwargs,
        )
        assert ok, reason
        name = "output" if out_shape is None else "out"
        inputs = {}

        def input_generator(test_config):
            rng = np.random.default_rng(int(np.prod(shape)) % 9973)
            x = rng.standard_normal(shape).astype(np.float32).astype(dtype)
            bias = None
            if bias_shape is not None:
                bias = rng.standard_normal(bias_shape).astype(np.float32).astype(epi["bias_dtype"] or dtype)
            out = None
            if out_shape is not None:
                out = rng.standard_normal(out_shape).astype(np.float32).astype(dtype)
            inputs.update(
                input=x.astype(np.float32),
                dtype=np.dtype(dtype),
                bias=None if bias is None else bias.astype(np.float32),
                out=None if out is None else out.astype(np.float32),
            )
            kernel_input = {
                "input": x,
                "size": kwargs.get("size"),
                "scale_factor": kwargs.get("scale_factor"),
                "mode": kwargs["mode"],
                "align_corners": kwargs.get("align_corners"),
                "recompute_scale_factor": kwargs.get("recompute_scale_factor"),
                "antialias": False,
                "out_scale": epi["out_scale"],
                "bias": bias,
                "activation": epi["activation"],
                "out_channel_offset": epi["out_channel_offset"],
            }
            if out is not None:
                kernel_input["out.must_alias_input"] = out
            return kernel_input

        def output_tensors(kernel_input):
            return {name: np.zeros(res_shape if out_shape is None else out_shape, dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=interpolate,
            torch_ref=torch_ref_wrapper(interpolate_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=_fused_comparator(inputs, kwargs, epi, name),
        )
