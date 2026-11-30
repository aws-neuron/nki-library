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
"""Integration tests for the kda_short_conv_prefill kernel (KDA prefill input preparation)."""

from typing import final

import neuron_dtypes as dt
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.experimental.kimi_k3.kda.kda_short_conv_prefill import kda_short_conv_prefill
from nkilib.experimental.kimi_k3.kda.kda_short_conv_prefill_torch import kda_short_conv_prefill_torch_ref

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

# An output passes when |out - ref| <= _ATOL + _RTOL * max|ref| everywhere. Kernel and reference both round the
# SiLU output to the input dtype, but the hardware SiLU and the reference's differ in the last float32 bits, which
# moves some roundings by one bf16 ulp (2^-8 to 2^-7 of the value). Measured on trn2 over the hardware cases: up
# to 0.30% of max|q|, 0.14% of max|k| and 0.21% of max|v|. _RTOL = 2^-7 is one bf16 ulp at the largest value;
# _ATOL keeps the bound above zero for an all-zero output.
_RTOL = 2**-7
_ATOL = 1e-6


def _generate_inputs(seqlen, n_heads, head_dim, kernel_width, dtype, zero_history=False):
    """qkv with its W - 1 history rows (random, or zeros for a new sequence) and tap-major conv weights."""
    rng = np.random.default_rng(1234)
    channels = 3 * n_heads * head_dim
    qkv = rng.standard_normal((seqlen + kernel_width - 1, channels), dtype=np.float32)
    if zero_history:
        qkv[: kernel_width - 1] = 0.0
    return {
        "qkv": dt.static_cast(qkv, dtype),
        "conv_weight": (rng.standard_normal((kernel_width, channels)) * 0.5).astype(np.float32),
        "n_heads": n_heads,
        "head_dim": head_dim,
        "q_scale": head_dim**-0.5,
        "eps": 1e-6,
    }


def _output_tensors(kernel_input):
    seqlen = kernel_input["qkv"].shape[0] - (kernel_input["conv_weight"].shape[0] - 1)
    shape = (kernel_input["n_heads"], seqlen, kernel_input["head_dim"])
    return {name: np.zeros(shape, dtype=np.float32) for name in ("q", "k", "v")}


def _reference_input(array: np.ndarray):
    """Hand the reference a 16-bit qkv in its own dtype, so that its SiLU output is rounded as the kernel's is."""
    if "bfloat16" in str(array.dtype):
        return torch.from_numpy(array.astype(np.float32)).to(torch.bfloat16)
    if array.dtype == np.float16:
        return torch.from_numpy(array)
    return None


_FAST = pytest.mark.fast

PARAM_NAMES = "seqlen, n_heads, head_dim, kernel_width, dtype, lnc_degree, zero_history"
ABBREVS = {
    "seqlen": "s",
    "n_heads": "nh",
    "head_dim": "hd",
    "kernel_width": "k",
    "dtype": "dt",
    "lnc_degree": "lnc",
    "zero_history": "zh",
}
TEST_PARAMS = [
    # Simulation-sized; the history rows are random (a later chunk of a sequence) unless zero_history.
    # The fast ones, with the input checks, cover every branch and compile configuration on each target.
    pytest.param(256, 1, 128, 4, nl.bfloat16, 2, False, marks=_FAST),  # one tile per program
    pytest.param(128, 1, 128, 4, nl.bfloat16, 1, True),  # a new sequence
    pytest.param(384, 1, 32, 2, nl.bfloat16, 2, False),  # three tiles: two on program 0
    pytest.param(200, 2, 32, 3, nl.bfloat16, 2, False),  # program 1 has a partial tile
    pytest.param(100, 2, 64, 4, nl.bfloat16, 2, False),  # under one tile: program 1 has no rows
    pytest.param(130, 2, 64, 3, nl.bfloat16, 1, False),  # a 2-row last tile
    pytest.param(128, 1, 64, 1, nl.bfloat16, 1, False),  # W = 1: no history rows
    pytest.param(256, 1, 32, 8, nl.bfloat16, 2, False),
    pytest.param(256, 2, 64, 4, nl.float32, 2, False, marks=_FAST),
    pytest.param(128, 1, 128, 3, nl.float16, 1, False, marks=_FAST),
    pytest.param(128, 10, 128, 4, nl.bfloat16, 1, False),  # C = 3840: the largest H that fits on trn2
    # Hardware: Kimi-K3's per-rank shapes in a TP=256 serving engine, and one other shape.
    (256, 3, 128, 4, nl.bfloat16, 2, False),
    (2048, 3, 128, 4, nl.bfloat16, 2, False),
    (4096, 3, 128, 4, nl.bfloat16, 2, False),
    (1000, 4, 64, 3, nl.bfloat16, 2, False),  # program 0 takes 4 tiles, program 1 3 tiles and 104 rows
]


def _bad_channels(kernel_input):
    kernel_input["n_heads"] = 2


def _bad_weight_dtype(kernel_input):
    kernel_input["conv_weight"] = dt.static_cast(kernel_input["conv_weight"], nl.bfloat16)


def _bad_weight_shape(kernel_input):
    kernel_input["conv_weight"] = np.zeros((4, kernel_input["qkv"].shape[1] + 1), dtype=np.float32)


def _too_many_channels(kernel_input):
    # 64 heads of 128: C = 24576, several times the per-partition SBUF of any target
    kernel_input.update(_generate_inputs(128, 64, 128, 4, nl.bfloat16))


# Calls the kernel rejects while tracing: (change to valid inputs, expected error message fragment)
VALIDATION_ERROR_PARAMS = [
    pytest.param(_bad_channels, "qkv must have 3 \\* n_heads \\* head_dim", marks=_FAST, id="channels"),
    pytest.param(_bad_weight_dtype, "conv_weight dtype must be float32", marks=_FAST, id="weight_dtype"),
    pytest.param(_bad_weight_shape, "conv_weight must be \\[W, C\\]", marks=_FAST, id="weight_shape"),
    pytest.param(_too_many_channels, "B of SBUF per partition", marks=_FAST, id="sbuf"),
]


@pytest_test_metadata(name="KDA short convolution prefill")
@pytest_marks(["attention", "kda", "prefill", "conv1d"])
@final
class TestKdaShortConvPrefill:
    """Causal short convolution + SiLU + per-head L2 norm of KDA prefill, against the PyTorch reference."""

    @pytest_parametrize(PARAM_NAMES, TEST_PARAMS, abbrevs=ABBREVS)
    def test_kda_short_conv_prefill(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        seqlen,
        n_heads,
        head_dim,
        kernel_width,
        dtype,
        lnc_degree,
        zero_history,
    ):
        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kda_short_conv_prefill,
            torch_ref=torch_ref_wrapper(kda_short_conv_prefill_torch_ref, input_dtype_converter=_reference_input),
            kernel_input_generator=lambda _: _generate_inputs(
                seqlen, n_heads, head_dim, kernel_width, dtype, zero_history=zero_history
            ),
            output_tensor_descriptor=_output_tensors,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc_degree),
            rtol=_RTOL,
            atol=_ATOL,
        )

    @pytest.mark.parametrize("make_invalid, error_match", VALIDATION_ERROR_PARAMS)
    def test_kda_short_conv_prefill_rejects_inputs(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        make_invalid,
        error_match: str,
    ):
        """
        The kernel_assert fires during tracing, which the test framework re-raises wrapped in a
        CompilationException, so this matches on the message.
        """

        def generate_inputs(_):
            kernel_input = _generate_inputs(128, 1, 64, 4, nl.bfloat16)
            make_invalid(kernel_input)
            return kernel_input

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kda_short_conv_prefill,
            torch_ref=torch_ref_wrapper(kda_short_conv_prefill_torch_ref, input_dtype_converter=_reference_input),
            kernel_input_generator=generate_inputs,
            output_tensor_descriptor=_output_tensors,
        )
        with pytest.raises(Exception, match=error_match):
            framework.run_test(
                test_config=None,
                compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=1),
                rtol=_RTOL,
                atol=_ATOL,
            )
