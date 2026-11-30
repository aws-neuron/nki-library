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

"""Tests for adaln_quant_kernel using UnitTestFramework."""

import functools
from typing import Any, Optional, final

import neuron_dtypes as dt
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
from nkilib_src.nkilib.core.utils.common_types import DtypeMode, NormType, QuantizationType
from nkilib_src.nkilib.experimental.norm.adaln_quant import AdaLNQuantKernelArgs, adaln_quant_kernel
from nkilib_src.nkilib.experimental.norm.adaln_quant_constants import AdaLNQuantConstants
from nkilib_src.nkilib.experimental.norm.adaln_quant_torch import adaln_quant_torch_ref
from typing_extensions import override

from test.integration.nkilib.utils.test_kernel_common import resolve_dtype_mode_for_torch_ref
from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    ModelTestType,
    Platforms,
    prepare_model_parametrize,
)
from test.utils.comparators import maxAllClose
from test.utils.metrics_collector import IMetricsCollector
from test.utils.model_test_configs import no_model_configs
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

try:
    from test.integration.nkilib.experimental.norm.test_adaln_quant_model_config import adaln_quant_model_configs
except ImportError:
    adaln_quant_model_configs = no_model_configs()

# Number of fp8 elements holding the appended fp32 dequant scale in the ROW layout.
_SCALE_TAIL = 4
# Max-mode tolerances vs the bf16-rounding reference; measured on trn2/trn3: scale <= 0.37% (one bf16 step on a row's
# amax, S >= 18900), bf16 out <= 0.5%, residual_out exact, fp8 within one step (0.0714). FP8/scale match rmsnorm_quant.
_FP8_RTOL = 0.072
_SCALE_RTOL = 0.007
_BF16_OUT_RTOL = 1e-2
_BF16_RESIDUAL_RTOL = 4e-3

# Residual-add mode of a test case: no fused add, plain add, or gated add.
_RESIDUAL_NONE = "none"
_RESIDUAL_PLAIN = "plain"
_RESIDUAL_GATED = "gated"


def _build_kernel_input(
    *,
    batch: int,
    seqlen: Optional[int],
    hidden: int,
    norm_type: NormType,
    quant_type: QuantizationType,
    modulation: bool,
    residual_mode: str,
    lower_bound: float,
    dtype_mode: DtypeMode,
    hidden_mean: float,
    vector_1d: bool,
    seed: int,
    dtype: Any = nl.bfloat16,
    dtype_overrides: Optional[dict[str, Any]] = None,
    omit_inputs: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build kernel inputs; ``seqlen=None`` gives a 2D ``[batch, hidden]`` input, ``vector_1d`` gives ``[H]`` vectors.

    ``dtype`` is the hidden dtype (also used for mul / add / residual); ``omit_inputs`` drops optional inputs.
    """
    rng = np.random.default_rng(seed)
    shape = (batch, hidden) if seqlen is None else (batch, seqlen, hidden)
    vector_shape = (hidden,) if vector_1d else (1, hidden)
    inputs: dict[str, Any] = {
        "hidden": (rng.standard_normal(shape) + hidden_mean).astype(dtype),
        "kargs": AdaLNQuantKernelArgs(
            norm_type=norm_type, quantization_type=quant_type, eps=1e-6, lower_bound=lower_bound
        ),
        "dtype_mode": dtype_mode,
    }
    if modulation:
        # AdaLN-style modulation: mul = 1 + scale, add = shift, both in the hidden dtype.
        inputs["mul"] = (1.0 + 0.1 * rng.standard_normal(vector_shape)).astype(dtype)
        inputs["add"] = (0.1 * rng.standard_normal(vector_shape)).astype(dtype)
    if residual_mode != _RESIDUAL_NONE:
        inputs["residual"] = rng.standard_normal(shape).astype(dtype)
    if residual_mode == _RESIDUAL_GATED:
        # The gate stays fp32 so the gated product accumulates in fp32.
        inputs["gate"] = (0.5 * rng.standard_normal(vector_shape)).astype(np.float32)
    for name, override_dtype in (dtype_overrides or {}).items():
        inputs[name] = inputs[name].astype(override_dtype)
    for name in omit_inputs:
        del inputs[name]
    return inputs


def _decode_row_output(inference_output: npt.NDArray[Any], shape: tuple, quant_np_dtype) -> tuple:
    """Split a ``[..., H + 4]`` ROW output into fp8 codes (as fp32) and the fp32 dequant scale."""
    hidden = shape[-1]
    full_fp8 = np.frombuffer(inference_output.view(dtype=nl.bfloat16), dtype=quant_np_dtype).reshape(
        *shape[:-1], hidden + _SCALE_TAIL
    )
    codes = dt.static_cast(full_fp8[..., :hidden], np.float32)
    scale_tail = np.ascontiguousarray(full_fp8[..., hidden : hidden + _SCALE_TAIL])
    dequant_scale = scale_tail.view(dtype=np.float32).reshape(*shape[:-1], 1)
    return codes, dequant_scale


def _decode_output(inference_output: npt.NDArray[Any], shape: tuple, dtype) -> npt.NDArray[Any]:
    """Reinterpret a kernel output holding ``dtype`` values (bf16 or fp32) as fp32."""
    return dt.static_cast(
        np.frombuffer(inference_output.view(dtype=nl.bfloat16), dtype=dtype).reshape(shape), np.float32
    )


# fmt: off
_PARAM_NAMES = \
    "batch, seqlen, hidden, lnc_degree, norm_type, quant_type, modulation, residual_mode, lower_bound, dtype_mode"

# Sim-runnable shapes (no 4096/5120/8192/16384 in the id, so simulation does not auto-skip them).
_UNIT_PARAMS = [
    # norm1-style: LayerNorm + AdaLN modulation + ROW, LNC2
    (1, 256, 1024, 2, NormType.LAYER_NORM, QuantizationType.ROW, True, _RESIDUAL_NONE, 0.0, DtypeMode.NON_OCP),
    # norm-only (NONE quant), single core, ragged token tile (200 % 128) and ragged hidden (640 % 512)
    (1, 200, 640, 1, NormType.LAYER_NORM, QuantizationType.NONE, True, _RESIDUAL_NONE, 0.0, DtypeMode.NON_OCP),
    # norm2-style: gated residual add + affine LayerNorm + ROW
    (1, 256, 1024, 2, NormType.LAYER_NORM, QuantizationType.ROW, True, _RESIDUAL_GATED, 0.0, DtypeMode.NON_OCP),
    # norm2-style with OCP fp8 (TRN3 only; skipped elsewhere)
    (1, 256, 1024, 2, NormType.LAYER_NORM, QuantizationType.ROW, True, _RESIDUAL_GATED, 0.0, DtypeMode.OCP),
    # norm2 with Identity norm: plain residual add + NO_NORM, no modulation, NONE quant
    pytest.param(1, 256, 1024, 2, NormType.NO_NORM, QuantizationType.NONE, False, _RESIDUAL_PLAIN, 0.0,
                 DtypeMode.NON_OCP, marks=pytest.mark.fast),
    # norm3-style: plain residual add + LayerNorm + modulation + ROW
    (2, 136, 1024, 2, NormType.LAYER_NORM, QuantizationType.ROW, True, _RESIDUAL_PLAIN, 0.0, DtypeMode.NON_OCP),
    # RMSNorm without modulation, ROW with a clip bound, single core
    pytest.param(1, 128, 1024, 1, NormType.RMS_NORM, QuantizationType.ROW, False, _RESIDUAL_NONE, 0.5,
                 DtypeMode.NON_OCP, marks=pytest.mark.fast),
    # lower_bound at or below 1e-6 disables the clip in both kernel and reference
    (1, 128, 1024, 1, NormType.LAYER_NORM, QuantizationType.ROW, True, _RESIDUAL_NONE, 5e-7, DtypeMode.NON_OCP),
    # gated residual + NONE quant (residual_out and bf16 out both checked), single core
    (1, 384, 1536, 1, NormType.LAYER_NORM, QuantizationType.NONE, True, _RESIDUAL_GATED, 0.0, DtypeMode.NON_OCP),
    # RMSNorm + modulation + NONE quant, LNC2
    (1, 256, 2048, 2, NormType.RMS_NORM, QuantizationType.NONE, True, _RESIDUAL_NONE, 0.0, DtypeMode.NON_OCP),
    # RMSNorm + modulation + ROW quant, ragged token and hidden tiles (mul applied before the per-token scale)
    (1, 200, 640, 1, NormType.RMS_NORM, QuantizationType.ROW, True, _RESIDUAL_NONE, 0.0, DtypeMode.NON_OCP),
    # RMSNorm + modulation + ROW quant behind a plain residual add (mul applied before the per-token scale)
    pytest.param(1, 256, 1024, 2, NormType.RMS_NORM, QuantizationType.ROW, True, _RESIDUAL_PLAIN, 0.0,
                 DtypeMode.NON_OCP, marks=pytest.mark.fast),
    # AUTO dtype mode resolves by platform
    pytest.param(1, 256, 1024, 2, NormType.LAYER_NORM, QuantizationType.ROW, True, _RESIDUAL_NONE, 0.0,
                 DtypeMode.AUTO, marks=pytest.mark.xfail_simulation(
                     reason="the simulator resolves DtypeMode.AUTO to OCP on gen3 (rmsnorm_quant AUTO shares this)")),
    # odd token count under LNC2 (last shard takes the remainder)
    (1, 257, 1024, 2, NormType.LAYER_NORM, QuantizationType.ROW, True, _RESIDUAL_GATED, 0.0, DtypeMode.NON_OCP),
]

# fmt: on

# Inputs with a dtype the kernel must reject, paired with the offending dtype.
_DTYPE_MISMATCH_PARAMS = [
    ("mul", np.float32),
    ("add", np.float32),
    ("residual", np.float32),
    ("gate", np.float16),
]
_DTYPE_MISMATCH_ABBREVS = {"tensor_name": "tn", "override_dtype": "odt"}

_ABBREVS = {
    "batch": "b",
    "seqlen": "s",
    "hidden": "h",
    "lnc_degree": "lnc",
    "norm_type": "nt",
    "quant_type": "qt",
    "modulation": "mod",
    "residual_mode": "res",
    "lower_bound": "lb",
    "dtype_mode": "dm",
}


@pytest_test_metadata(name="AdaLN Quantization", tags=["model"])
@pytest_marks(["adaln", "norm", "quantization"])
@final
class TestAdaLNQuantKernel:
    """Test class for the fused AdaLN + quantization kernel."""

    def _run_test(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        *,
        batch: int,
        seqlen: Optional[int],
        hidden: int,
        lnc_degree: int,
        norm_type: NormType,
        quant_type: QuantizationType,
        modulation: bool,
        residual_mode: str,
        lower_bound: float = 0.0,
        dtype_mode: DtypeMode = DtypeMode.NON_OCP,
        hidden_mean: float = 0.0,
        vector_1d: bool = False,
        dtype: Any = nl.bfloat16,
        dtype_overrides: Optional[dict[str, Any]] = None,
        omit_inputs: tuple[str, ...] = (),
        seed: int = 42,
        is_negative_test: bool = False,
        collector: Optional[IMetricsCollector] = None,
    ):
        if dtype_mode == DtypeMode.OCP and not platform_target.is_trn3():
            pytest.skip("DtypeMode.OCP only exercises the OCP path on TRN3")
        resolved_dtype_mode = resolve_dtype_mode_for_torch_ref(dtype_mode, platform_target)
        quant_np_dtype = dt.float8_e4m3fn if resolved_dtype_mode == DtypeMode.OCP else dt.float8_e4m3
        is_row = quant_type == QuantizationType.ROW
        has_residual = residual_mode != _RESIDUAL_NONE
        shape = (batch, hidden) if seqlen is None else (batch, seqlen, hidden)

        def input_generator(_):
            return _build_kernel_input(
                batch=batch,
                seqlen=seqlen,
                hidden=hidden,
                norm_type=norm_type,
                quant_type=quant_type,
                modulation=modulation,
                residual_mode=residual_mode,
                lower_bound=lower_bound,
                dtype_mode=dtype_mode,
                hidden_mean=hidden_mean,
                vector_1d=vector_1d,
                seed=seed,
                dtype=dtype,
                dtype_overrides=dtype_overrides,
                omit_inputs=omit_inputs,
            )

        def output_tensors(_):
            # Order matches the kernel's return: (residual_out, out) when residual is given.
            outputs = {}
            if has_residual:
                outputs["residual_out"] = np.ndarray(shape=shape, dtype=dtype)
            if is_row:
                outputs["out"] = np.ndarray(shape=(*shape[:-1], hidden + _SCALE_TAIL), dtype=quant_np_dtype)
            else:
                outputs["out"] = np.ndarray(shape=shape, dtype=dtype)
            return outputs

        ref_extras: dict[str, Any] = {}

        # preserve_lower_precision keeps bf16 inputs as torch.bfloat16, so the reference can model the
        # kernel's bf16 tile stores (it does not round an fp32 hidden).
        @functools.partial(torch_ref_wrapper, preserve_lower_precision=True)
        def _torch_ref(
            hidden,
            kargs,
            mul=None,
            add=None,
            dtype_mode=DtypeMode.NON_OCP,  # noqa: ARG001 - matches kernel signature; AUTO pre-resolved above
            residual=None,
            gate=None,
        ):
            result = adaln_quant_torch_ref(
                hidden=hidden,
                kargs=kargs,
                mul=mul,
                add=add,
                dtype_mode=resolved_dtype_mode,
                residual=residual,
                gate=gate,
            )
            ref_extras["dequant_scale"] = result["dequant_scale"]
            out = {"out": result["quant"] if is_row else result["y"]}
            if has_residual:
                out["residual_out"] = result["residual_out"]
            return out

        def _comparator(golden_dict, output_tensors):
            out_golden = golden_dict["out"]

            class _OutValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    if not is_row:
                        return maxAllClose(
                            _decode_output(inference_output, shape, dtype), out_golden, rtol=_BF16_OUT_RTOL, verbose=1
                        )
                    codes, dequant_scale = _decode_row_output(inference_output, shape, quant_np_dtype)
                    passed = maxAllClose(codes, dt.static_cast(out_golden, np.float32), rtol=_FP8_RTOL, verbose=1)
                    passed &= maxAllClose(dequant_scale, ref_extras["dequant_scale"], rtol=_SCALE_RTOL, verbose=1)
                    return passed

            validators = {
                "out": CustomValidatorWithOutputTensorData(
                    validator=_OutValidator, output_ndarray=output_tensors["out"]
                )
            }
            if has_residual:
                residual_golden = golden_dict["residual_out"]

                class _ResidualValidator(CustomValidator):
                    @override
                    def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                        return maxAllClose(
                            _decode_output(inference_output, shape, dtype),
                            residual_golden,
                            rtol=_BF16_RESIDUAL_RTOL,
                            verbose=1,
                        )

                validators["residual_out"] = CustomValidatorWithOutputTensorData(
                    validator=_ResidualValidator, output_ndarray=output_tensors["residual_out"]
                )
            return validators

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=adaln_quant_kernel,
            torch_ref=_torch_ref,
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
            collector=collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc_degree, platform_target=platform_target),
            is_negative_test=is_negative_test,
            custom_comparator=_comparator,
        )

    @pytest_parametrize(_PARAM_NAMES, _UNIT_PARAMS, abbrevs=_ABBREVS)
    def test_adaln_quant_unit(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        seqlen: int,
        hidden: int,
        lnc_degree: int,
        norm_type: NormType,
        quant_type: QuantizationType,
        modulation: bool,
        residual_mode: str,
        lower_bound: float,
        dtype_mode: DtypeMode,
    ):
        """Branch coverage at sim-runnable shapes: norm type, quant type, modulation, residual/gate, LNC."""
        self._run_test(
            test_manager,
            platform_target,
            batch=batch,
            seqlen=seqlen,
            hidden=hidden,
            lnc_degree=lnc_degree,
            norm_type=norm_type,
            quant_type=quant_type,
            modulation=modulation,
            residual_mode=residual_mode,
            lower_bound=lower_bound,
            dtype_mode=dtype_mode,
        )

    @pytest.mark.fast
    def test_adaln_quant_2d_input(self, test_manager: Orchestrator, platform_target: Platforms):
        """2D ``[tokens, hidden]`` input; every other case feeds a 3D tensor."""
        self._run_test(
            test_manager,
            platform_target,
            batch=128,
            seqlen=None,
            hidden=512,
            lnc_degree=2,
            norm_type=NormType.LAYER_NORM,
            quant_type=QuantizationType.ROW,
            modulation=True,
            residual_mode=_RESIDUAL_NONE,
        )

    @pytest.mark.fast
    def test_adaln_quant_1d_vectors(self, test_manager: Orchestrator, platform_target: Platforms):
        """Rank-1 ``[H]`` mul / add / gate (e.g. an affine LayerNorm gamma / beta); other cases use ``[1, H]``."""
        self._run_test(
            test_manager,
            platform_target,
            batch=1,
            seqlen=256,
            hidden=1024,
            lnc_degree=2,
            norm_type=NormType.LAYER_NORM,
            quant_type=QuantizationType.ROW,
            modulation=True,
            residual_mode=_RESIDUAL_GATED,
            vector_1d=True,
        )

    def test_adaln_quant_large_mean(self, test_manager: Orchestrator, platform_target: Platforms):
        """Rows with a large mean relative to their spread stress the LayerNorm variance reduction."""
        self._run_test(
            test_manager,
            platform_target,
            batch=1,
            seqlen=256,
            hidden=1024,
            lnc_degree=2,
            norm_type=NormType.LAYER_NORM,
            quant_type=QuantizationType.NONE,
            modulation=True,
            residual_mode=_RESIDUAL_NONE,
            hidden_mean=32.0,
        )

    def test_adaln_quant_fp32_hidden(self, test_manager: Orchestrator, platform_target: Platforms):
        """fp32 hidden (and mul / add / residual / gate): the kernel computes in fp32 end to end."""
        self._run_test(
            test_manager,
            platform_target,
            batch=1,
            seqlen=256,
            hidden=1024,
            lnc_degree=2,
            norm_type=NormType.LAYER_NORM,
            quant_type=QuantizationType.ROW,
            modulation=True,
            residual_mode=_RESIDUAL_GATED,
            dtype=np.float32,
        )

    def test_adaln_quant_gate_hidden_dtype(self, test_manager: Orchestrator, platform_target: Platforms):
        """A gate in the hidden dtype (bf16) instead of fp32; it gets its own bf16 ones vector."""
        self._run_test(
            test_manager,
            platform_target,
            batch=1,
            seqlen=256,
            hidden=1024,
            lnc_degree=2,
            norm_type=NormType.LAYER_NORM,
            quant_type=QuantizationType.ROW,
            modulation=True,
            residual_mode=_RESIDUAL_GATED,
            dtype_overrides={"gate": nl.bfloat16},
        )

    @pytest_parametrize(
        "omitted, norm_type, quant_type",
        [
            ("mul", NormType.LAYER_NORM, QuantizationType.NONE),
            ("add", NormType.LAYER_NORM, QuantizationType.NONE),
            ("mul", NormType.RMS_NORM, QuantizationType.ROW),
            ("add", NormType.RMS_NORM, QuantizationType.ROW),
        ],
        abbrevs={"omitted": "om", "norm_type": "nt", "quant_type": "qt"},
    )
    def test_adaln_quant_single_modulation_vector(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        omitted: str,
        norm_type: NormType,
        quant_type: QuantizationType,
    ):
        """Only one of mul / add is given; every other modulated case passes both.

        On the RMSNorm path, add-only skips the mul-before-scale step and mul-only skips the add.
        """
        self._run_test(
            test_manager,
            platform_target,
            batch=1,
            seqlen=256,
            hidden=1024,
            lnc_degree=2,
            norm_type=norm_type,
            quant_type=quant_type,
            modulation=True,
            residual_mode=_RESIDUAL_NONE,
            omit_inputs=(omitted,),
        )

    @pytest_parametrize("tensor_name, override_dtype", _DTYPE_MISMATCH_PARAMS, abbrevs=_DTYPE_MISMATCH_ABBREVS)
    def test_adaln_quant_dtype_mismatch_rejected(
        self, test_manager: Orchestrator, platform_target: Platforms, tensor_name: str, override_dtype
    ):
        """mul/add/residual must match the hidden dtype and gate must be fp32 or the hidden dtype."""
        self._run_test(
            test_manager,
            platform_target,
            batch=1,
            seqlen=128,
            hidden=512,
            lnc_degree=1,
            norm_type=NormType.LAYER_NORM,
            quant_type=QuantizationType.ROW,
            modulation=True,
            residual_mode=_RESIDUAL_GATED,
            dtype_overrides={tensor_name: override_dtype},
            is_negative_test=True,
        )

    def test_adaln_quant_too_few_tokens_for_lnc_rejected(self, test_manager: Orchestrator, platform_target: Platforms):
        """Fewer tokens than LNC programs is rejected at input validation."""
        self._run_test(
            test_manager,
            platform_target,
            batch=1,
            seqlen=1,
            hidden=512,
            lnc_degree=2,
            norm_type=NormType.LAYER_NORM,
            quant_type=QuantizationType.ROW,
            modulation=True,
            residual_mode=_RESIDUAL_NONE,
            is_negative_test=True,
        )

    def test_adaln_quant_outer_dim_above_max_rejected(self, test_manager: Orchestrator, platform_target: Platforms):
        """An outer (token) dimension above MAX_S is rejected at input validation."""
        self._run_test(
            test_manager,
            platform_target,
            batch=1,
            seqlen=AdaLNQuantConstants.MAX_S + 1,
            hidden=128,
            lnc_degree=1,
            norm_type=NormType.LAYER_NORM,
            quant_type=QuantizationType.NONE,
            modulation=False,
            residual_mode=_RESIDUAL_NONE,
            is_negative_test=True,
        )

    def test_adaln_quant_hidden_above_max_rejected(self, test_manager: Orchestrator, platform_target: Platforms):
        """A hidden dimension above MAX_H is rejected at input validation."""
        self._run_test(
            test_manager,
            platform_target,
            batch=1,
            seqlen=128,
            hidden=AdaLNQuantConstants.MAX_H + 128,
            lnc_degree=1,
            norm_type=NormType.LAYER_NORM,
            quant_type=QuantizationType.NONE,
            modulation=False,
            residual_mode=_RESIDUAL_NONE,
            is_negative_test=True,
        )

    @pytest.mark.fast
    def test_adaln_quant_mx_rejected(self, test_manager: Orchestrator, platform_target: Platforms):
        """MX output is not supported: AdaLNQuantKernelArgs rejects it at construction."""
        self._run_test(
            test_manager,
            platform_target,
            batch=1,
            seqlen=128,
            hidden=512,
            lnc_degree=1,
            norm_type=NormType.LAYER_NORM,
            quant_type=QuantizationType.MX,
            modulation=True,
            residual_mode=_RESIDUAL_NONE,
            is_negative_test=True,
        )


@pytest_marks(["adaln", "norm", "quantization", "model"])
@final
class TestAdaLNQuantModel:
    """Model-driven tests for the AdaLN quantization kernel, organized by tier.

    Carries no @pytest_test_metadata of its own: one annotation per file is enforced, and the
    kernel is already named by the class above.
    """

    _OPTIMAL_PARAMS, _OPTIMAL_IDS = prepare_model_parametrize(
        {ModelTestType.OPTIMAL: adaln_quant_model_configs.get(ModelTestType.OPTIMAL, [])}
    )

    @pytest.mark.optimal
    @pytest.mark.parametrize(_PARAM_NAMES, _OPTIMAL_PARAMS, ids=_OPTIMAL_IDS)
    def test_optimal(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        collector: IMetricsCollector,
        batch: int,
        seqlen: int,
        hidden: int,
        lnc_degree: int,
        norm_type: NormType,
        quant_type: QuantizationType,
        modulation: bool,
        residual_mode: str,
        lower_bound: float,
        dtype_mode: DtypeMode,
    ):
        """OPTIMAL: Wan2.2-14B DiT norm sites (H = 5120) and the MAX_H boundary."""
        TestAdaLNQuantKernel()._run_test(
            test_manager,
            platform_target,
            batch=batch,
            seqlen=seqlen,
            hidden=hidden,
            lnc_degree=lnc_degree,
            norm_type=norm_type,
            quant_type=quant_type,
            modulation=modulation,
            residual_mode=residual_mode,
            lower_bound=lower_bound,
            dtype_mode=dtype_mode,
            collector=collector,
        )
