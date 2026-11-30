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

"""Unit tests for UnitTestFramework utilities."""

import inspect
import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from neuron_dtypes import bfloat16 as np_bfloat16
from neuron_dtypes import float8_e4m3fn as np_float8_e4m3fn
from neuron_dtypes import static_cast as np_static_cast

from test.unit.fetched_weights_fakes import make_bound_test_manager, make_record, stand_in
from test.utils.common_dataclasses import (
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    LazyGoldenGenerator,
    ValidationArgs,
)
from test.utils.unit_test_collective_framework import (
    validate_cross_rank_consistency,
)
from test.utils.unit_test_framework import (
    UnitTestFramework,
    check_unused_parameters,
    filter_kernel_input,
    filter_ref_input,
    torch_ref_wrapper,
    validate_input_keys,
    validate_input_memory_layout,
    validate_torch_ref_signature,
)


class TestValidateTorchRefSignature:
    """Tests for validate_torch_ref_signature."""

    def test_matching_signatures_pass(self):
        """Matching signatures should not raise."""

        def kernel(a, b, c=None):
            pass

        def torch_ref(a, b, c=None):
            pass

        validate_torch_ref_signature(kernel, torch_ref)  # Should not raise

    def test_missing_param_in_ref_raises(self):
        """Missing parameter in torch_ref should raise ValueError."""

        def kernel(a, b, c):
            pass

        def torch_ref(a, b):
            pass

        with pytest.raises(ValueError, match="Missing in torch_ref.*'c'"):
            validate_torch_ref_signature(kernel, torch_ref)

    def test_extra_param_in_ref_raises(self):
        """Extra parameter in torch_ref should raise ValueError."""

        def kernel(a, b):
            pass

        def torch_ref(a, b, extra):
            pass

        with pytest.raises(ValueError, match="Extra in torch_ref.*'extra'"):
            validate_torch_ref_signature(kernel, torch_ref)


class TestCheckUnusedParameters:
    """Tests for check_unused_parameters."""

    def test_all_params_used_passes(self):
        """Function with all parameters used should not raise."""

        def func(a, b):
            return a + b

        check_unused_parameters(func)  # Should not raise

    def test_unused_param_raises(self):
        """Function with unused parameter should raise ValueError."""

        def func(a, b, unused):
            return a + b

        with pytest.raises(ValueError, match="unused.*may be unused"):
            check_unused_parameters(func)

    def test_multiple_unused_params_raises(self):
        """Function with multiple unused parameters should list all."""

        def func(a, unused1, unused2):
            return a

        with pytest.raises(ValueError, match="unused1.*unused2|unused2.*unused1"):
            check_unused_parameters(func)


class TestTorchRefWrapper:
    """Tests for torch_ref_wrapper."""

    def test_numpy_to_torch_conversion(self):
        """Wrapper should convert numpy arrays to torch tensors."""

        @torch_ref_wrapper
        def ref_func(x):
            assert isinstance(x, torch.Tensor)
            return x * 2

        result = ref_func(x=np.array([1.0, 2.0], dtype=np.float32))
        assert "out" in result
        assert isinstance(result["out"], np.ndarray)
        np.testing.assert_array_equal(result["out"], [2.0, 4.0])

    def test_float16_upcast_to_float32(self):
        """Wrapper should upcast float16 to float32 for CPU compatibility."""

        @torch_ref_wrapper
        def ref_func(x):
            assert x.dtype == torch.float32  # Should be upcasted
            return x

        result = ref_func(x=np.array([1.0], dtype=np.float16))
        assert result["out"].dtype == np.float32

    def test_uint32_to_int32_conversion(self):
        """Wrapper should convert uint32 to int32 (torch doesn't support uint32)."""

        @torch_ref_wrapper
        def ref_func(x):
            assert x.dtype == torch.int32
            return x

        result = ref_func(x=np.array([1, 2], dtype=np.uint32))
        assert result["out"].dtype == np.int32

    def test_dict_output_conversion(self):
        """Wrapper should handle dict outputs with multiple tensors."""

        @torch_ref_wrapper
        def ref_func(x):
            return {"a": x, "b": x * 2}

        result = ref_func(x=np.array([1.0], dtype=np.float32))
        assert "a" in result and "b" in result
        np.testing.assert_array_equal(result["a"], [1.0])
        np.testing.assert_array_equal(result["b"], [2.0])

    def test_none_values_skipped(self):
        """Wrapper should pass None values through to torch_ref."""

        @torch_ref_wrapper
        def ref_func(x, bias=None):
            assert bias is None  # None should be passed through
            return x

        result = ref_func(x=np.array([1.0], dtype=np.float32), bias=None)
        np.testing.assert_array_equal(result["out"], [1.0])

    def test_bfloat16_to_float32_conversion(self):
        """Wrapper should convert bfloat16 to float32 (torch.from_numpy doesn't support bfloat16)."""

        @torch_ref_wrapper
        def ref_func(x):
            assert x.dtype == torch.float32  # Should be converted from bfloat16
            return x

        bf16_array = np.array([1.0, 2.0]).astype(np_bfloat16)
        result = ref_func(x=bf16_array)
        assert result["out"].dtype == np.float32

    def test_non_tensor_return_passthrough(self):
        """Wrapper should pass through non-tensor/non-dict returns."""

        @torch_ref_wrapper
        def ref_func(x):
            return {"value": 42, "name": "test"}  # Non-tensor values in dict

        result = ref_func(x=np.array([1.0], dtype=np.float32))
        assert result["value"] == 42
        assert result["name"] == "test"

    def test_scalar_passthrough(self):
        """Wrapper should pass through scalar non-array values."""

        @torch_ref_wrapper
        def ref_func(x, scale=2.0):
            assert scale == 2.0  # Scalar should pass through
            return x * scale

        result = ref_func(x=np.array([1.0], dtype=np.float32), scale=2.0)
        np.testing.assert_array_equal(result["out"], [2.0])

    def test_non_dict_non_tensor_return(self):
        """Wrapper should pass through non-dict/non-tensor returns as-is."""

        @torch_ref_wrapper
        def ref_func(x):
            return [1, 2, 3]  # Return a list (not dict or tensor)

        result = ref_func(x=np.array([1.0], dtype=np.float32))
        assert result == [1, 2, 3]


class TestCheckUnusedParametersEdgeCases:
    """Edge case tests for check_unused_parameters."""

    def test_builtin_function_skipped(self):
        """Built-in functions without source should be skipped."""
        # Built-in functions can't have source retrieved
        check_unused_parameters(len)  # Should not raise


class TestUnitTestFramework:
    """Tests for UnitTestFramework class."""

    def test_init_validates_signature(self):
        """Framework should validate signatures on init."""

        def kernel(a, b):
            pass

        def torch_ref(a, c):  # Mismatched param name
            pass

        mock_manager = MagicMock()
        with pytest.raises(ValueError, match="Missing in torch_ref"):
            UnitTestFramework(
                test_manager=mock_manager,
                kernel_entry=kernel,
                torch_ref=torch_ref,
                kernel_input_generator=lambda x: {},
                output_tensor_descriptor=lambda x: {},
            )

    def test_init_with_check_unused_params(self):
        """Framework should check unused params when enabled."""

        def kernel(a, unused):
            return a

        def torch_ref(a, unused):
            return a

        mock_manager = MagicMock()
        with pytest.raises(ValueError, match="unused.*may be unused"):
            UnitTestFramework(
                test_manager=mock_manager,
                kernel_entry=kernel,
                torch_ref=torch_ref,
                kernel_input_generator=lambda x: {},
                output_tensor_descriptor=lambda x: {},
                check_unused_params=True,
            )

    def test_run_test_validates_extra_keys(self):
        """run_test should raise on extra keys in kernel_input."""

        def kernel(a, b):
            pass

        def torch_ref(a, b):
            pass

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {"a": 1, "b": 2, "extra_typo": 3},
            output_tensor_descriptor=lambda x: {},
        )

        with pytest.raises(ValueError, match="extra_typo.*don't match"):
            framework.run_test(test_config=None, compiler_args=MagicMock())

    def test_run_test_validates_missing_required(self):
        """run_test should raise on missing required parameters."""

        def kernel(a, b):  # Both required
            pass

        def torch_ref(a, b):
            pass

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {"a": 1},  # Missing 'b'
            output_tensor_descriptor=lambda x: {},
        )

        with pytest.raises(ValueError, match="missing required.*b"):
            framework.run_test(test_config=None, compiler_args=MagicMock())

    def test_run_test_allows_optional_missing(self):
        """run_test should allow missing optional parameters."""

        def kernel(a, b=None):  # b is optional
            pass

        def torch_ref(a, b=None):
            return {"out": a}

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {"a": np.array([1.0])},  # b missing but optional
            output_tensor_descriptor=lambda x: {"out": np.array([1.0])},
        )

        # Should not raise - b is optional
        framework.run_test(test_config=None, compiler_args=MagicMock())
        mock_manager.execute.assert_called_once()

    def test_run_test_with_inference_args(self):
        """run_test should pass inference_args to kernel_args when provided."""

        def kernel(a):
            pass

        def torch_ref(a):
            return {"out": a}

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {"a": np.array([1.0])},
            output_tensor_descriptor=lambda x: {"out": np.array([1.0])},
        )

        mock_inference_args = MagicMock()
        framework.run_test(test_config=None, compiler_args=MagicMock(), inference_args=mock_inference_args)
        mock_manager.execute.assert_called_once()
        # Verify inference_args was set on kernel_args
        call_args = mock_manager.execute.call_args[0][0]
        assert call_args.inference_args == mock_inference_args

    def test_run_test_lazy_golden_generator(self):
        """run_test should create lazy golden generator that returns cached ref_result."""

        def kernel(a):
            pass

        def torch_ref(a):
            return {"out": a * 2}

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {"a": np.array([1.0, 2.0])},
            output_tensor_descriptor=lambda x: {"out": np.array([0.0, 0.0])},
        )

        framework.run_test(test_config=None, compiler_args=MagicMock())
        # Get the lazy_golden from kernel_args and call its generator
        kernel_args = mock_manager.execute.call_args[0][0]
        lazy_golden = kernel_args.validation_args.golden_output
        result = lazy_golden.lazy_golden_generator()
        np.testing.assert_array_equal(result["out"], [2.0, 4.0])

    def test_run_test_handles_must_alias_input(self):
        """run_test should handle .must_alias_input suffix correctly."""

        def kernel(a, output):
            return a, output

        def torch_ref(a, output):
            return {"out": a}

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {
                "a": np.array([1.0]),
                "output.must_alias_input": np.array([0.0]),
            },
            output_tensor_descriptor=lambda x: {"out": np.array([1.0])},
        )

        framework.run_test(test_config=None, compiler_args=MagicMock())
        mock_manager.execute.assert_called_once()

    def test_run_test_filters_extra_key_for_ref(self):
        """run_test should filter keys present in kernel but not in torch_ref."""

        def kernel(a, extra_kernel_param):
            pass

        def torch_ref(a, extra_kernel_param):  # Must match for signature validation
            return {"out": a}

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {
                "a": np.array([1.0]),
                "extra_kernel_param": 42,
            },
            output_tensor_descriptor=lambda x: {"out": np.array([1.0])},
        )

        framework.run_test(test_config=None, compiler_args=MagicMock())
        mock_manager.execute.assert_called_once()

    def test_run_test_defers_torch_ref_to_lazy_golden(self):
        """run_test should not call torch_ref eagerly; it should be deferred to lazy golden."""

        def kernel(a):
            pass

        mock_torch_ref = MagicMock(return_value={"out": np.array([2.0])})
        # Signature must match kernel for __init__ validation
        mock_torch_ref.__signature__ = inspect.signature(kernel)

        mock_manager = MagicMock()

        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=mock_torch_ref,
            kernel_input_generator=lambda x: {"a": np.array([1.0])},
            output_tensor_descriptor=lambda x: {"out": np.array([1.0])},
        )

        framework.run_test(test_config=None, compiler_args=MagicMock())
        # torch_ref should NOT have been called during run_test
        mock_torch_ref.assert_not_called()
        # But lazy_golden_generator should be set (not None)
        kernel_args = mock_manager.execute.call_args[0][0]
        lazy_golden = kernel_args.validation_args.golden_output
        assert lazy_golden.lazy_golden_generator is not None
        # Calling .golden triggers torch_ref
        result = lazy_golden.golden
        mock_torch_ref.assert_called_once()
        np.testing.assert_array_equal(result["out"], [2.0])

    def test_run_test_lazy_golden_validates_output_keys(self):
        """Lazy golden should validate output keys when accessed."""

        def kernel(a):
            pass

        def torch_ref(a):
            return {"out": a, "extra": a * 2}

        mock_manager = MagicMock()

        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {"a": np.array([1.0])},
            output_tensor_descriptor=lambda x: {"out": np.array([1.0])},
        )

        framework.run_test(test_config=None, compiler_args=MagicMock())
        kernel_args = mock_manager.execute.call_args[0][0]
        lazy_golden = kernel_args.validation_args.golden_output
        # Output key mismatch should raise when .golden is accessed
        with pytest.raises(ValueError, match="Output tensor mismatch"):
            _ = lazy_golden.golden

    def test_run_test_lazy_golden_validates_extra_output_keys(self):
        """Lazy golden should catch extra keys in output_tensor_descriptor."""

        def kernel(a):
            pass

        def torch_ref(a):
            return {"out": a}

        mock_manager = MagicMock()

        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {"a": np.array([1.0])},
            output_tensor_descriptor=lambda x: {"out": np.array([1.0]), "unused": np.array([0.0])},
        )

        framework.run_test(test_config=None, compiler_args=MagicMock())
        kernel_args = mock_manager.execute.call_args[0][0]
        with pytest.raises(ValueError, match="Output tensor mismatch"):
            _ = kernel_args.validation_args.golden_output.golden

    def test_run_test_calls_collector_with_metadata(self):
        """run_test should call collector.match_and_add_metadata_dimensions when metadata is provided."""

        def kernel(a):
            pass

        def torch_ref(a):
            return {}

        mock_manager = MagicMock()
        mock_collector = MagicMock()
        metadata_key = {"ln": 2, "ae": True}
        metadata_list = [{"test_settings": {"ln": 2, "ae": True}, "model_settings": {"model": "test"}}]

        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {"a": 1},
            output_tensor_descriptor=lambda x: {},
            collector=mock_collector,
        )

        with patch("test.utils.unit_test_framework.load_model_configs", return_value=metadata_list) as mock_load:
            framework.run_test(
                test_config=None,
                compiler_args=MagicMock(),
                metadata={"config_name": "test_moe_block", "key": metadata_key},
            )
            mock_load.assert_called_once_with("test_moe_block")
        mock_collector.match_and_add_metadata_dimensions.assert_called_once_with(metadata_key, metadata_list)

    def test_run_test_skips_collector_when_no_metadata(self):
        """run_test should not call collector when metadata is None."""

        def kernel(a):
            pass

        def torch_ref(a):
            return {}

        mock_manager = MagicMock()
        mock_collector = MagicMock()

        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {"a": 1},
            output_tensor_descriptor=lambda x: {},
            collector=mock_collector,
        )
        framework.run_test(
            test_config=None,
            compiler_args=MagicMock(),
        )
        mock_collector.match_and_add_metadata_dimensions.assert_not_called()

    def test_custom_comparator_receives_torch_ref_golden(self):
        """custom_comparator should receive golden from torch_ref, not compute it independently."""

        def kernel(a):
            pass

        def torch_ref(a):
            return {"out": a * 3}

        received = {}

        def comparator(golden_dict, output_tensors):
            received.update(golden_dict)
            return {
                "out": CustomValidatorWithOutputTensorData(
                    validator=type("V", (CustomValidator,), {"validate": lambda self, x: True}),
                    output_ndarray=output_tensors["out"],
                )
            }

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: {"a": np.array([2.0])},
            output_tensor_descriptor=lambda _: {"out": np.array([0.0])},
        )
        framework.run_test(test_config=None, compiler_args=MagicMock(), custom_comparator=comparator)

        # Trigger lazy golden to invoke comparator
        kernel_args = mock_manager.execute.call_args[0][0]
        _ = kernel_args.validation_args.golden_output.golden
        np.testing.assert_array_equal(received["out"], [6.0])

    def test_custom_comparator_result_used_as_validation(self):
        """Framework should use comparator's returned CustomValidatorWithOutputTensorData."""

        def kernel(a):
            pass

        def torch_ref(a):
            return {"out": a}

        validator_cls = type("V", (CustomValidator,), {"validate": lambda self, x: True})

        def comparator(golden_dict, output_tensors):
            return {
                "out": CustomValidatorWithOutputTensorData(
                    validator=validator_cls,
                    output_ndarray=np.zeros((2,)),
                )
            }

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: {"a": np.array([1.0, 2.0])},
            output_tensor_descriptor=lambda _: {"out": np.zeros((2,))},
        )
        framework.run_test(test_config=None, compiler_args=MagicMock(), custom_comparator=comparator)

        kernel_args = mock_manager.execute.call_args[0][0]
        result = kernel_args.validation_args.golden_output.golden
        assert isinstance(result["out"], CustomValidatorWithOutputTensorData)
        assert result["out"].validator is validator_cls

    def test_custom_comparator_and_custom_validation_args_exclusive(self):
        """Passing both custom_comparator and custom_validation_args should raise."""

        def kernel(a):
            pass

        def torch_ref(a):
            return {"out": a}

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: {"a": np.array([1.0])},
            output_tensor_descriptor=lambda _: {"out": np.array([0.0])},
        )

        with pytest.raises(ValueError, match="mutually exclusive"):
            framework.run_test(
                test_config=None,
                compiler_args=MagicMock(),
                custom_validation_args=MagicMock(spec=ValidationArgs),
                custom_comparator=lambda g, o: {},
            )

    # ── trace_only mode ──

    def test_trace_only_init_without_torch_ref(self):
        """trace_only=True should allow torch_ref=None and output_tensor_descriptor=None."""

        def kernel(a):
            pass

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            kernel_input_generator=lambda x: {"a": 1},
            trace_only=True,
        )
        assert framework.trace_only is True
        assert framework.reference is None

    def test_trace_only_false_without_torch_ref_raises(self):
        """trace_only=False (default) with torch_ref=None should raise."""

        def kernel(a):
            pass

        mock_manager = MagicMock()
        with pytest.raises(ValueError, match="torch_ref is required"):
            UnitTestFramework(
                test_manager=mock_manager,
                kernel_entry=kernel,
                kernel_input_generator=lambda x: {"a": 1},
            )

    def test_trace_only_false_without_output_tensor_descriptor_raises(self):
        """trace_only=False with output_tensor_descriptor=None should raise."""

        def kernel(a):
            pass

        def torch_ref(a):
            return {"out": a}

        mock_manager = MagicMock()
        with pytest.raises(ValueError, match="output_tensor_descriptor is required"):
            UnitTestFramework(
                test_manager=mock_manager,
                kernel_entry=kernel,
                torch_ref=torch_ref,
                kernel_input_generator=lambda x: {"a": 1},
            )

    def test_trace_only_run_test_calls_execute(self):
        """trace_only run_test should call test_manager.execute with no golden generator."""

        def kernel(a):
            pass

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            kernel_input_generator=lambda x: {"a": np.array([1.0])},
            trace_only=True,
        )
        framework.run_test(test_config=None, compiler_args=MagicMock())
        mock_manager.execute.assert_called_once()
        kernel_args = mock_manager.execute.call_args[0][0]
        assert kernel_args.validation_args.golden_output.lazy_golden_generator is None

    def test_trace_only_run_test_validates_input_keys(self):
        """trace_only run_test should still validate kernel_input keys."""

        def kernel(a):
            pass

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            kernel_input_generator=lambda x: {"a": 1, "extra_typo": 2},
            trace_only=True,
        )
        with pytest.raises(ValueError, match="extra_typo.*don't match"):
            framework.run_test(test_config=None, compiler_args=MagicMock())


class TestFetchedWeightValidation:
    """A test whose weights come from a fetched-weight store compares no outputs.

    The arrays its input generator returns for those weights only stand in for them, so a golden computed from the
    arrays would not match what the kernel computes with the stored weights.
    """

    @staticmethod
    def _run(manager, ran=None, **run_kwargs):
        """Run a test of a kernel with one stored weight ``w`` on ``manager`` and return the ``KernelArgs`` it executes.

        The reference function appends ``"torch_ref"`` to the list ``ran`` whenever it runs.
        """

        def kernel(a, w):
            pass

        def torch_ref(a, w):
            if ran is not None:
                ran.append("torch_ref")
            return {"out": a * 2}

        framework = UnitTestFramework(
            test_manager=manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda _: {"a": np.array([1.0, 2.0]), "w": np.zeros((2, 3))},
            output_tensor_descriptor=lambda _: {"out": np.zeros((2, 4), dtype=np.float16)},
        )
        framework.run_test(test_config=None, compiler_args=MagicMock(), **run_kwargs)

        manager.execute.assert_called_once()
        return manager.execute.call_args[0][0]

    @pytest.mark.parametrize("with_comparator", [False, True], ids=["reference", "custom_comparator"])
    def test_a_bound_store_gives_execute_the_output_shapes_and_no_golden(self, with_comparator):
        ran: list[str] = []

        def comparator(golden, outputs):
            ran.append("comparator")
            return {}

        run_kwargs = {"custom_comparator": comparator} if with_comparator else {}
        kernel_args = self._run(make_bound_test_manager(), ran, **run_kwargs)

        golden_output = kernel_args.validation_args.golden_output
        assert isinstance(golden_output, LazyGoldenGenerator)
        assert golden_output.lazy_golden_generator is None
        assert golden_output.golden is None
        assert list(golden_output.output_ndarray) == ["out"]
        np.testing.assert_array_equal(golden_output.output_ndarray["out"], np.zeros((2, 4), dtype=np.float16))
        assert golden_output.output_ndarray["out"].dtype == np.float16
        assert ran == []

    def test_a_bound_store_does_not_use_the_golden_of_custom_validation_args(self):
        custom = ValidationArgs(
            golden_output=LazyGoldenGenerator(
                output_ndarray={"out": np.zeros((2, 4), dtype=np.float16)},
                lazy_golden_generator=lambda: {"out": np.ones((2, 4), dtype=np.float16)},
            )
        )

        kernel_args = self._run(make_bound_test_manager(), custom_validation_args=custom)

        assert kernel_args.validation_args is not custom
        assert kernel_args.validation_args.golden_output.golden is None

    @pytest.mark.parametrize("form", ["golden_generator", "validators"])
    def test_a_bound_store_compiles_the_outputs_that_custom_validation_args_declares(self, form):
        # The outputs differ from the descriptor's in name, shape and dtype, as they do when a test compares against a
        # golden of its own.
        declared = {"y": np.zeros((5, 6), dtype=np.float32), "z": np.zeros(7, dtype=np.float16)}
        if form == "golden_generator":

            def golden():
                raise AssertionError("a test bound to a store computes no golden")

            golden_output = LazyGoldenGenerator(output_ndarray=declared, lazy_golden_generator=golden)
        else:
            validator = type("V", (CustomValidator,), {"validate": lambda self, x: True})
            golden_output = {
                name: CustomValidatorWithOutputTensorData(validator=validator, output_ndarray=array)
                for name, array in declared.items()
            }

        kernel_args = self._run(
            make_bound_test_manager(), custom_validation_args=ValidationArgs(golden_output=golden_output)
        )

        compiled = kernel_args.validation_args.golden_output
        assert isinstance(compiled, LazyGoldenGenerator)
        assert {name: (array.shape, array.dtype) for name, array in compiled.output_ndarray.items()} == {
            "y": ((5, 6), np.dtype(np.float32)),
            "z": ((7,), np.dtype(np.float16)),
        }

    def test_a_bound_store_warns_that_validation_is_skipped(self, caplog):
        record = make_record()

        with caplog.at_level(logging.INFO):
            self._run(make_bound_test_manager(record))

        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any(record.label in line and "skip" in line.lower() for line in warnings), caplog.messages
        assert not any("custom_" in line for line in warnings), "nothing was dropped"

    @pytest.mark.parametrize(
        "dropped, kept",
        [("custom_validation_args", "custom_comparator"), ("custom_comparator", "custom_validation_args")],
    )
    def test_a_bound_store_warns_which_custom_validation_it_drops(self, caplog, dropped, kept):
        given = {
            "custom_validation_args": ValidationArgs(
                golden_output=LazyGoldenGenerator(output_ndarray={}, lazy_golden_generator=None)
            ),
            "custom_comparator": lambda golden, outputs: {},
        }

        with caplog.at_level(logging.INFO):
            self._run(make_bound_test_manager(), **{dropped: given[dropped]})

        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any(dropped in line for line in warnings), caplog.messages
        assert not any(kept in line for line in warnings), caplog.messages

    def test_trace_only_is_unchanged_by_a_bound_store(self):
        def kernel(a, w, out):
            pass

        manager = make_bound_test_manager()
        framework = UnitTestFramework(
            test_manager=manager,
            kernel_entry=kernel,
            kernel_input_generator=lambda _: {
                "a": np.zeros(2),
                "w": np.zeros((2, 3)),
                "out.must_alias_input": np.zeros((2, 4)),
            },
            trace_only=True,
        )

        framework.run_test(test_config=None, compiler_args=MagicMock())

        golden_output = manager.execute.call_args[0][0].validation_args.golden_output
        assert golden_output.lazy_golden_generator is None
        assert list(golden_output.output_ndarray) == ["out"]


class TestTorchRefWrapperPreserveLowerPrecision:
    """Tests for torch_ref_wrapper with preserve_lower_precision=True."""

    def test_bfloat16_input_preserved_as_torch_bfloat16(self):
        """With preserve_lower_precision, bfloat16 inputs should arrive as torch.bfloat16."""

        @torch_ref_wrapper
        def ref_default(x):
            assert x.dtype == torch.float32, "Default should promote to float32"
            return x

        wrapped_preserve = torch_ref_wrapper(
            lambda x: (setattr(wrapped_preserve, '_seen_dtype', x.dtype), x)[1],
            preserve_lower_precision=True,
        )

        # Need proper signature for the lambda
        def ref_preserve(x):
            assert x.dtype == torch.bfloat16, f"Expected bfloat16, got {x.dtype}"
            return x

        wrapped = torch_ref_wrapper(ref_preserve, preserve_lower_precision=True)
        bf16_array = np.array([1.0, 2.0]).astype(np_bfloat16)
        wrapped(x=bf16_array)  # Should not raise

    def test_bfloat16_output_cast_back(self):
        """With preserve_lower_precision, output should be cast back to bfloat16 numpy."""

        def ref_func(x):
            return x * 2  # bfloat16 in, bfloat16 out

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        bf16_array = np.array([1.0, 2.0]).astype(np_bfloat16)
        result = wrapped(x=bf16_array)
        assert str(result["out"].dtype) == "bfloat16"

    def test_bfloat16_default_returns_float32(self):
        """Without preserve_lower_precision, bfloat16 output should be float32."""

        def ref_func(x):
            return x * 2

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=False)
        bf16_array = np.array([1.0, 2.0]).astype(np_bfloat16)
        result = wrapped(x=bf16_array)
        assert result["out"].dtype == np.float32

    def test_bfloat16_intermediate_truncation_matches_numpy(self):
        """preserve_lower_precision should produce bit-identical results to numpy bfloat16 arithmetic."""

        np.random.seed(123)
        a = np_static_cast(np.random.randn(64), np_bfloat16)
        b = np_static_cast(np.random.randn(64), np_bfloat16)

        # Numpy bfloat16 arithmetic (truncates intermediates)
        expected = np_static_cast(a * b + a, np_bfloat16)

        # Torch ref with preserve_lower_precision
        def ref_func(x, y):
            return {"out": x * y + x}

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        result = wrapped(x=a, y=b)

        assert np.array_equal(expected.view(np.uint16), result["out"].view(np.uint16)), (
            "Should be bit-identical to numpy bfloat16 arithmetic"
        )

    def test_float32_input_unaffected(self):
        """preserve_lower_precision should not affect float32 inputs/outputs."""

        def ref_func(x):
            return x * 2

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        f32_array = np.array([1.5, 2.5], dtype=np.float32)
        result = wrapped(x=f32_array)
        assert result["out"].dtype == np.float32
        np.testing.assert_array_equal(result["out"], [3.0, 5.0])

    def test_dict_output_all_keys_cast_back(self):
        """With preserve_lower_precision, all dict output tensors should be cast back."""

        def ref_func(x):
            return {"a": x, "b": x * 2}

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        bf16_array = np.array([1.0]).astype(np_bfloat16)
        result = wrapped(x=bf16_array)
        assert str(result["a"].dtype) == "bfloat16"
        assert str(result["b"].dtype) == "bfloat16"

    def test_non_tensor_values_in_dict_unaffected(self):
        """Non-tensor values in dict output should pass through unchanged."""

        def ref_func(x):
            return {"out": x, "count": 42}

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        bf16_array = np.array([1.0]).astype(np_bfloat16)
        result = wrapped(x=bf16_array)
        assert str(result["out"].dtype) == "bfloat16"
        assert result["count"] == 42

    def test_scalar_passthrough_with_bfloat16(self):
        """Scalar kwargs should pass through even with bfloat16 inputs."""

        def ref_func(x, backward=False):
            assert backward is True
            return x

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        bf16_array = np.array([1.0]).astype(np_bfloat16)
        result = wrapped(x=bf16_array, backward=True)
        assert str(result["out"].dtype) == "bfloat16"

    def test_single_tensor_return_with_preserve(self):
        """preserve_lower_precision should work with single tensor return (not dict)."""

        def ref_func(x):
            return x * 2  # Returns a single tensor, not a dict

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        bf16_array = np.array([1.0, 3.0]).astype(np_bfloat16)
        result = wrapped(x=bf16_array)
        assert str(result["out"].dtype) == "bfloat16"


class TestTorchRefWrapperDtypeConverters:
    """Tests for torch_ref_wrapper with input_dtype_converter and output_dtype_converter."""

    def test_input_dtype_converter_called_for_bfloat16(self):
        """input_dtype_converter should be called with numpy array for bfloat16 inputs."""
        seen = {}

        def converter(value):
            seen['dtype_str'] = str(value.dtype)
            seen['value_type'] = type(value)
            return torch.from_numpy(value.astype(np.float32)).to(torch.bfloat16)

        def ref_func(x):
            assert x.dtype == torch.bfloat16
            return x.float()

        wrapped = torch_ref_wrapper(ref_func, input_dtype_converter=converter)
        bf16_array = np.array([1.0, 2.0]).astype(np_bfloat16)
        wrapped(x=bf16_array)
        assert seen['dtype_str'] == 'bfloat16'
        assert seen['value_type'] == np.ndarray

    def test_input_dtype_converter_none_falls_through(self):
        """Returning None from input_dtype_converter should use default behavior."""

        def converter(value):
            return None  # fall through to default

        def ref_func(x):
            assert x.dtype == torch.float32, "Should be float32 (default behavior)"
            return x

        wrapped = torch_ref_wrapper(ref_func, input_dtype_converter=converter)
        bf16_array = np.array([1.0]).astype(np_bfloat16)
        wrapped(x=bf16_array)  # Should not raise

    def test_input_dtype_converter_called_for_int32(self):
        """input_dtype_converter is called for all numpy inputs; returning None falls back to default."""
        called = {'count': 0}

        def converter(value):
            called['count'] += 1
            return None

        def ref_func(x):
            return x.float()

        wrapped = torch_ref_wrapper(ref_func, input_dtype_converter=converter)
        int_array = np.array([1, 2, 3], dtype=np.int32)
        wrapped(x=int_array)
        assert called['count'] == 1

    def test_output_dtype_converter_called_for_custom_dtype(self):
        """output_dtype_converter should be called and its result used when non-None."""

        def converter(tensor):
            if tensor.dtype == torch.bfloat16:
                return tensor.float().numpy().astype(np.float64)
            return None

        def ref_func(x):
            return x.to(torch.bfloat16)

        wrapped = torch_ref_wrapper(ref_func, output_dtype_converter=converter)
        f32_array = np.array([1.0, 2.0], dtype=np.float32)
        result = wrapped(x=f32_array)
        assert result["out"].dtype == np.float64

    def test_output_dtype_converter_none_falls_through(self):
        """Returning None from output_dtype_converter should use default behavior."""

        def converter(tensor):
            return None

        def ref_func(x):
            return x

        wrapped = torch_ref_wrapper(ref_func, output_dtype_converter=converter)
        f32_array = np.array([1.0], dtype=np.float32)
        result = wrapped(x=f32_array)
        assert result["out"].dtype == np.float32

    def test_output_dtype_converter_with_dict_output(self):
        """output_dtype_converter should apply to each tensor in dict output."""
        call_count = {'n': 0}

        def converter(tensor):
            call_count['n'] += 1
            return None  # use default for all

        def ref_func(x):
            return {"a": x, "b": x * 2}

        wrapped = torch_ref_wrapper(ref_func, output_dtype_converter=converter)
        f32_array = np.array([1.0], dtype=np.float32)
        wrapped(x=f32_array)
        assert call_count['n'] == 2

    def test_both_converters_together(self):
        """input_dtype_converter and output_dtype_converter should work together."""

        def in_converter(value):
            if 'bfloat16' in str(value.dtype):
                return torch.from_numpy(value.astype(np.float32)).to(torch.bfloat16)
            return None

        def out_converter(tensor):
            if tensor.dtype == torch.bfloat16:
                return np_static_cast(tensor.float().numpy(), np_bfloat16)
            return None

        def ref_func(x):
            assert x.dtype == torch.bfloat16
            return x * 2

        wrapped = torch_ref_wrapper(ref_func, input_dtype_converter=in_converter, output_dtype_converter=out_converter)
        bf16_array = np.array([1.0, 2.0]).astype(np_bfloat16)
        result = wrapped(x=bf16_array)
        assert str(result["out"].dtype) == "bfloat16"


class TestTorchRefWrapperBackwardCompat:
    """Verify preserve_lower_precision behavior is unchanged when no custom converters are provided."""

    def test_bfloat16_still_upcasts_to_f32_without_preserve(self):
        """Without preserve_lower_precision, bf16 input should arrive as fp32."""

        def ref_func(x):
            assert x.dtype == torch.float32
            return x

        wrapped = torch_ref_wrapper(ref_func)
        bf16_array = np.array([1.0, 2.0]).astype(np_bfloat16)
        wrapped(x=bf16_array)

    def test_bfloat16_preserved_with_preserve_flag(self):
        """With preserve_lower_precision, bf16 input should arrive as torch.bfloat16."""

        def ref_func(x):
            assert x.dtype == torch.bfloat16
            return x

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        bf16_array = np.array([1.0, 2.0]).astype(np_bfloat16)
        wrapped(x=bf16_array)

    def test_bfloat16_output_castback_with_preserve_flag(self):
        """With preserve_lower_precision, output should be cast back to bf16 numpy."""

        def ref_func(x):
            return x * 2

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        bf16_array = np.array([1.0, 2.0]).astype(np_bfloat16)
        result = wrapped(x=bf16_array)
        assert str(result["out"].dtype) == "bfloat16"

    def test_fp8_still_upcasts_to_f32_without_converter(self):
        """Without custom converter, fp8 input should arrive as fp32."""

        def ref_func(x):
            assert x.dtype == torch.float32
            return x

        wrapped = torch_ref_wrapper(ref_func)
        fp8_array = np.array([1.0, 2.0]).astype(np_float8_e4m3fn)
        wrapped(x=fp8_array)

    def test_fp8_still_upcasts_to_f32_with_preserve_flag(self):
        """With preserve_lower_precision but no converter, fp8 input should still be fp32."""

        def ref_func(x):
            assert x.dtype == torch.float32, f"Expected float32, got {x.dtype}"
            return x

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        fp8_array = np.array([1.0, 2.0]).astype(np_float8_e4m3fn)
        wrapped(x=fp8_array)

    def test_fp8_output_castback_with_preserve_flag(self):
        """With preserve_lower_precision, fp8 output should be cast back to fp8 numpy."""

        def ref_func(x):
            return x * 2

        wrapped = torch_ref_wrapper(ref_func, preserve_lower_precision=True)
        fp8_array = np.array([1.0, 0.5]).astype(np_float8_e4m3fn)
        result = wrapped(x=fp8_array)
        assert str(result["out"].dtype) == "float8_e4m3fn"


class TestValidateInputKeys:
    """Tests for validate_input_keys shared helper."""

    def test_valid_keys_pass(self):
        def kernel(a, b, c=None):
            pass

        validate_input_keys({"a": 1, "b": 2}, kernel)  # Should not raise

    def test_extra_key_raises(self):
        def kernel(a):
            pass

        with pytest.raises(ValueError, match="extra.*don't match"):
            validate_input_keys({"a": 1, "extra": 2}, kernel)

    def test_missing_required_raises(self):
        def kernel(a, b):
            pass

        with pytest.raises(ValueError, match="missing required.*b"):
            validate_input_keys({"a": 1}, kernel)

    def test_optional_missing_ok(self):
        def kernel(a, b=None):
            pass

        validate_input_keys({"a": 1}, kernel)  # Should not raise

    def test_must_alias_input_accepted(self):
        def kernel(a, output):
            return a, output

        validate_input_keys({"a": 1, "output.must_alias_input": 2}, kernel)

    def test_must_alias_input_satisfies_required(self):
        def kernel(a, output):
            return a, output

        # "output" is required but provided as "output.must_alias_input"
        validate_input_keys({"a": 1, "output.must_alias_input": 2}, kernel)

    def test_must_alias_input_unknown_base_raises(self):
        def kernel(a):
            pass

        with pytest.raises(ValueError, match="unknown.must_alias_input.*don't match"):
            validate_input_keys({"a": 1, "unknown.must_alias_input": 2}, kernel)


class TestValidateInputMemoryLayout:
    """Tests for validate_input_memory_layout shared helper."""

    def test_c_ordered_and_non_array_inputs_pass(self):
        validate_input_memory_layout({"a": np.zeros((4, 8)), "flag": True, "n": 3, "none": None})

    def test_strided_view_passes(self):
        # Neither C- nor F-contiguous; np.save writes these in C order.
        strided = np.zeros((2, 3, 4)).transpose(0, 2, 1)
        assert not strided.flags.c_contiguous and not strided.flags.f_contiguous
        validate_input_memory_layout({"a": strided})

    def test_single_element_and_1d_arrays_pass(self):
        # Both flags are set for these, so they are not Fortran-only.
        validate_input_memory_layout({"a": np.zeros((1, 1)), "b": np.zeros(5)})

    @pytest.mark.parametrize("shape", [(1, 512), (512, 1), (512,), (2, 3)])
    def test_zero_stride_stand_ins_pass_whatever_their_shape(self, shape):
        # A stand-in for a stored weight has no memory behind it: all its strides are zero, so it is neither C- nor
        # F-contiguous, whatever its shape, and the check lets it pass.
        validate_input_memory_layout({"w": stand_in(np_bfloat16, shape)})

    @pytest.mark.parametrize(
        "make_array",
        [
            pytest.param(lambda: np.zeros((8, 4)).T, id="2d_transpose"),
            pytest.param(
                lambda: np.broadcast_to(np.ones((1, 16)), (128, 16)).astype(np.float32), id="broadcast_astype"
            ),
            pytest.param(lambda: np.zeros((1, 1, 8, 128)).transpose(0, 1, 3, 2), id="permute_unit_leading_dims"),
            pytest.param(lambda: torch.zeros(1, 1, 8, 128).permute(0, 1, 3, 2).numpy(), id="torch_permute_numpy"),
        ],
    )
    def test_fortran_ordered_input_raises(self, make_array):
        array = make_array()
        with pytest.raises(ValueError, match=r"Fortran-ordered.*'bad \(shape=.*np\.ascontiguousarray"):
            validate_input_memory_layout({"ok": np.zeros(3), "bad": array})

    def test_fix_suggested_in_error_resolves_it(self):
        validate_input_memory_layout({"a": np.ascontiguousarray(np.zeros((8, 4)).T)})

    def test_run_test_rejects_fortran_ordered_input(self):
        def kernel(a):
            pass

        def torch_ref(a):
            return {"out": a}

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            torch_ref=torch_ref,
            kernel_input_generator=lambda x: {"a": np.zeros((8, 4)).T},
            output_tensor_descriptor=lambda x: {"out": np.zeros((4, 8))},
        )

        with pytest.raises(ValueError, match="Fortran-ordered"):
            framework.run_test(test_config=None, compiler_args=MagicMock())
        mock_manager.execute.assert_not_called()

    def test_trace_only_run_test_rejects_fortran_ordered_input(self):
        def kernel(a):
            pass

        mock_manager = MagicMock()
        framework = UnitTestFramework(
            test_manager=mock_manager,
            kernel_entry=kernel,
            kernel_input_generator=lambda x: {"a": np.zeros((8, 4)).T},
            trace_only=True,
        )

        with pytest.raises(ValueError, match="Fortran-ordered"):
            framework.run_test(test_config=None, compiler_args=MagicMock())
        mock_manager.execute.assert_not_called()


class TestFilterKernelInput:
    """Tests for filter_kernel_input shared helper."""

    def test_filters_to_kernel_params(self):
        def kernel(a, b):
            pass

        result = filter_kernel_input({"a": 1, "b": 2, "extra": 3}, kernel)
        # extra is not in kernel params but validate_input_keys would catch it;
        # filter_kernel_input just silently drops it
        assert result == {"a": 1, "b": 2}

    def test_preserves_must_alias_input(self):
        def kernel(a, output):
            return a, output

        result = filter_kernel_input({"a": 1, "output.must_alias_input": 2}, kernel)
        assert result == {"a": 1, "output.must_alias_input": 2}

    def test_drops_unknown_must_alias(self):
        def kernel(a):
            pass

        result = filter_kernel_input({"a": 1, "unknown.must_alias_input": 2}, kernel)
        assert result == {"a": 1}


class TestFilterRefInput:
    """Tests for filter_ref_input shared helper."""

    def test_filters_to_ref_params(self):
        def torch_ref(a, b):
            pass

        result = filter_ref_input({"a": 1, "b": 2, "extra": 3}, torch_ref)
        assert result == {"a": 1, "b": 2}

    def test_must_alias_input_stripped_and_copied(self):
        def torch_ref(a, output):
            pass

        arr = np.array([1.0, 2.0])
        result = filter_ref_input({"a": 1, "output.must_alias_input": arr}, torch_ref)
        assert "output" in result
        # Should be a copy, not the same object
        assert result["output"] is not arr
        np.testing.assert_array_equal(result["output"], arr)

    def test_non_copyable_must_alias_passed_through(self):
        def torch_ref(a, scale):
            pass

        result = filter_ref_input({"a": 1, "scale.must_alias_input": 2.0}, torch_ref)
        assert result == {"a": 1, "scale": 2.0}


class TestValidateCrossRankConsistency:
    """Tests for validate_cross_rank_consistency shared helper."""

    def test_consistent_shapes_pass(self):
        rank0 = {"a": np.zeros((2, 3)), "b": np.ones((4,))}

        def gen(rank_id):
            return {"a": np.zeros((2, 3)), "b": np.ones((4,))}

        validate_cross_rank_consistency(gen, rank0, 2)  # Should not raise

    def test_shape_mismatch_raises(self):
        rank0 = {"a": np.zeros((2, 3))}

        def gen(rank_id):
            return {"a": np.zeros((2, 4))}

        with pytest.raises(ValueError, match="'a'.*shape mismatch"):
            validate_cross_rank_consistency(gen, rank0, 2)

    def test_dtype_mismatch_raises(self):
        rank0 = {"a": np.zeros((2,), dtype=np.float32)}

        def gen(rank_id):
            return {"a": np.zeros((2,), dtype=np.float16)}

        with pytest.raises(ValueError, match="'a'.*dtype mismatch"):
            validate_cross_rank_consistency(gen, rank0, 2)

    def test_non_array_values_ignored(self):
        rank0 = {"a": np.zeros((2,)), "scale": 1.0, "flag": True}

        def gen(rank_id):
            return {"a": np.zeros((2,)), "scale": 99.0, "flag": False}

        validate_cross_rank_consistency(gen, rank0, 2)  # Should not raise

    def test_mismatch_on_later_rank_raises(self):
        rank0 = {"a": np.zeros((2, 3))}

        def gen(rank_id):
            if rank_id == 3:
                return {"a": np.zeros((2, 4))}
            return {"a": np.zeros((2, 3))}

        with pytest.raises(ValueError, match="rank 0.*vs rank 3"):
            validate_cross_rank_consistency(gen, rank0, 4)
