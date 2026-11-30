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
"""Unit tests for the compile configuration each kernel invocation reports as a coverage item."""

import json

import ml_dtypes
import numpy as np
import pytest

from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    JunitProperty,
    KernelArgs,
    LazyGoldenGenerator,
    PerRankLazyInputGenerator,
    Platforms,
    ValidationArgs,
)
from test.utils.test_orchestrator import COVERAGE_ITEM_PROPERTY, CompileConfig, Orchestrator


def my_kernel(**_kwargs):
    """Stands in for a kernel: CompileConfig reads only its name."""


class _AcceptAll(CustomValidator):
    def validate(self, inference_output) -> bool:
        return True


def _kernel_args(kernel_input, lnc: int = 2, golden_output=None) -> KernelArgs:
    return KernelArgs(
        kernel_func=my_kernel,
        compiler_input=CompilerArgs(platform_target=Platforms.TRN2, logical_nc_config=lnc),
        kernel_input=kernel_input,
        validation_args=ValidationArgs(golden_output=golden_output) if golden_output is not None else None,
    )


class TestCompileConfigOf:
    def test_records_kernel_lnc_and_array_input_dtypes(self):
        kernel_input = {
            "x": np.zeros([2, 4], dtype=np.int32),
            "w": np.zeros([4, 4], dtype=ml_dtypes.bfloat16),
            "compute_dtype": "float32",
            "quant_dtype": ml_dtypes.float8_e4m3fn,
            "num_tiles": 3,
            "bias": None,
        }
        config = CompileConfig.of(_kernel_args(kernel_input, lnc=1))
        assert config == CompileConfig(
            kernel="my_kernel",
            lnc=1,
            input_dtypes={"x": "int32", "w": "bfloat16"},
            output_dtypes={},
        )

    def test_records_output_dtypes_from_the_golden_placeholders(self):
        golden = LazyGoldenGenerator(output_ndarray={"out": np.zeros(4, dtype=ml_dtypes.float8_e5m2)})
        config = CompileConfig.of(_kernel_args({"x": np.zeros(4, np.float16)}, golden_output=golden))
        assert config.output_dtypes == {"out": "float8_e5m2"}

    def test_records_output_dtypes_from_validators(self):
        golden = {
            "scale": CustomValidatorWithOutputTensorData(validator=_AcceptAll, output_ndarray=np.zeros(1, np.float32))
        }
        config = CompileConfig.of(_kernel_args({"x": np.zeros(4, np.float16)}, golden_output=golden))
        assert config.output_dtypes == {"scale": "float32"}

    def test_per_rank_inputs_use_rank_zero(self):
        generated_ranks: list[int] = []

        def generate(rank_id):
            generated_ranks.append(rank_id)
            return {"x_in": np.zeros(8, np.float32)}

        config = CompileConfig.of(_kernel_args(PerRankLazyInputGenerator(generate)))
        assert config.input_dtypes == {"x_in": "float32"}
        assert generated_ranks == [0]

    def test_no_inputs(self):
        assert CompileConfig.of(_kernel_args(None)).input_dtypes == {}


class TestCompileConfigToJson:
    def test_is_canonical_across_argument_order(self):
        first = CompileConfig.of(_kernel_args({"a": np.zeros(1, np.int8), "b": np.zeros(1, np.uint8)}))
        second = CompileConfig.of(_kernel_args({"b": np.zeros(1, np.uint8), "a": np.zeros(1, np.int8)}))
        assert first.to_json() == second.to_json()
        assert json.loads(first.to_json())["input_dtypes"] == {"a": "int8", "b": "uint8"}

    @pytest.mark.parametrize(
        "other",
        [
            _kernel_args({"x": np.zeros(1, np.int32)}, lnc=1),
            _kernel_args({"x": np.zeros(1, np.uint32)}, lnc=2),
        ],
        ids=["lnc", "dtype"],
    )
    def test_differs_when_lnc_or_a_dtype_differs(self, other):
        base = CompileConfig.of(_kernel_args({"x": np.zeros(1, np.int32)}, lnc=2))
        assert CompileConfig.of(other).to_json() != base.to_json()


class TestRecordCompileConfig:
    def test_reports_the_config_as_a_coverage_item(self):
        recorded: list[JunitProperty] = []
        orchestrator = object.__new__(Orchestrator)
        orchestrator.record_property = recorded.append
        kernel_under_test = _kernel_args({"x": np.zeros(1, np.int32)})

        orchestrator._record_compile_config(kernel_under_test)

        assert recorded == [JunitProperty(COVERAGE_ITEM_PROPERTY, CompileConfig.of(kernel_under_test).to_json())]

    def test_records_nothing_without_a_recorder(self):
        orchestrator = object.__new__(Orchestrator)
        orchestrator.record_property = None
        orchestrator._record_compile_config(_kernel_args({"x": np.zeros(1, np.int32)}))
