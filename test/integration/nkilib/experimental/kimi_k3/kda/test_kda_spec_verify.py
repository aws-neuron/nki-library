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
"""Integration tests for the KDA speculative-decoding verify kernel (kda_spec_verify)."""

from typing import final

import numpy as np
import pytest
from nkilib.experimental.kimi_k3.kda.kda_spec_verify import kda_spec_verify
from nkilib.experimental.kimi_k3.kda.kda_spec_verify_torch import kda_spec_verify_torch_ref

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.negative_test_helpers import assert_negative_test_case
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_HEAD_DIM = 128
_torch_ref = torch_ref_wrapper(kda_spec_verify_torch_ref)

# Tolerances against the fp32 token-by-token reference, in the comparator's default mode:
# |kernel - ref| <= atol + rtol * max|ref|. The kernel exponentiates cumulative and anchored
# log decays on the Scalar Engine, whose fp32 exp measured up to 1.1e-5 relative error on
# [-5, 0] (6e-8 on [-0.06, 0]); the reference's exp is correctly rounded. Measured on trn2
# over the 14 cases below: out up to 3.5e-6 and committed_state up to 1.1e-6 of max|ref|
# (the CPU simulator, whose exp is exact, stays within 4.2e-7). rtol is about 30 times the
# largest error measured; atol keeps the bound above zero for an all-zero output.
_RTOL = 1e-4
_ATOL = 1e-6

_ABBREVS = {"batch": "b", "n_heads": "nh", "window": "win", "decay": "decay", "lnc": "lnc"}


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)


def _generate_inputs(batch: int, n_heads: int, window: int, decay: str) -> dict:
    """Inputs of one verify step, already activated as the kernel expects them.

    decay sets the per-channel log decay g: "wide" is uniform in [-5, 0] (Kimi-K3's gate range),
    "saturated" is -5 everywhere (the largest anchored exponents), "weak" is -0.05 |N(0, 1)|, and
    "corr" is weak decay with strongly correlated keys (the largest entries of (I + L)^-1).
    Sequence 0 accepted every commit token, sequence 1 is new (its state is NaN, which the kernel
    must not read, and all its commit tokens are masked), and the others accepted
    (3 b + 2) mod (window + 1) of them; masked commit tokens carry g = beta = 0.
    """
    rng = np.random.default_rng(42)
    shape = (batch, 2 * window, n_heads, _HEAD_DIM)
    if decay == "corr":
        shared = rng.standard_normal((batch, 1, n_heads, _HEAD_DIM))
        keys = _l2_normalize(shared + 0.3 * rng.standard_normal(shape))
    else:
        keys = _l2_normalize(rng.standard_normal(shape))
    values = rng.standard_normal(shape)
    if decay == "wide":
        log_decay = -5.0 * rng.random(shape)
    elif decay == "saturated":
        log_decay = np.full(shape, -5.0)
    else:
        log_decay = -0.05 * np.abs(rng.standard_normal(shape))
    if decay == "corr":
        write = 0.5 + 0.5 * rng.random(shape[:3])
    else:
        write = 1.0 / (1.0 + np.exp(-rng.standard_normal(shape[:3])))
    queries = _l2_normalize(rng.standard_normal((batch, window, n_heads, _HEAD_DIM))) * _HEAD_DIM**-0.5
    state = 0.1 * rng.standard_normal((batch, n_heads, _HEAD_DIM, _HEAD_DIM))
    has_initial_state = np.ones((batch, 1), dtype=np.int32)
    for seq in range(batch):
        n_accepted = window if seq == 0 else (3 * seq + 2) % (window + 1)
        if seq == 1:
            n_accepted = 0
            has_initial_state[seq, 0] = 0
            state[seq] = np.nan
        log_decay[seq, n_accepted:window] = 0.0
        write[seq, n_accepted:window] = 0.0

    def f32(x):
        return np.ascontiguousarray(x, dtype=np.float32)

    return {
        "state": f32(state),
        "has_initial_state": has_initial_state,
        "commit_k": f32(keys[:, :window]),
        "commit_v": f32(values[:, :window]),
        "commit_g": f32(log_decay[:, :window]),
        "commit_beta": f32(write[:, :window]),
        "q": f32(queries),
        "k": f32(keys[:, window:]),
        "v": f32(values[:, window:]),
        "g": f32(log_decay[:, window:]),
        "beta": f32(write[:, window:]),
    }


def _output_tensors(kernel_input: dict) -> dict:
    batch, window, n_heads, head_dim = kernel_input["q"].shape
    return {
        "out": np.zeros((batch, window, n_heads, head_dim), dtype=np.float32),
        "committed_state": np.zeros((batch, n_heads, head_dim, head_dim), dtype=np.float32),
    }


def _run(test_manager: Orchestrator, platform_target: Platforms, inputs: dict, lnc: int):
    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=kda_spec_verify,
        torch_ref=_torch_ref,
        kernel_input_generator=lambda _: inputs,
        output_tensor_descriptor=_output_tensors,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
        rtol=_RTOL,
        atol=_ATOL,
    )


@pytest_test_metadata(name="KDA Spec Verify", pytest_marks=["attention", "kda", "spec_decode"])
@final
class TestKdaSpecVerify:
    """Commit tokens then window tokens of a speculative-decoding verify step, against the token-by-token recurrence."""

    _PARAMS = "batch, n_heads, window, decay, lnc"

    # Small cases (each program holds one group of sequences, except the LNC1 case, which holds
    # two groups of different sizes). The fast ones, with the input checks, cover every branch and
    # compile configuration of the kernel on each target.
    small_cases = [
        pytest.param(2, 3, 4, "wide", 2),
        # Odd batch: the two programs take 2 and 1 sequences.
        pytest.param(3, 2, 8, "saturated", 2),
        # RW = 2 puts the anchor on the first token.
        pytest.param(4, 1, 2, "weak", 2),
        pytest.param(4, 3, 8, "corr", 2, marks=pytest.mark.fast),
        # One program, groups of 2 and 1 sequences (floor(128 / (16 * 3)) = 2).
        pytest.param(3, 3, 16, "wide", 1, marks=pytest.mark.fast),
    ]
    # Kimi-K3 per-rank shapes (H = 3) and the extremes of RW and H. B = 16 at RW = 8 and B = 8 at
    # RW = 16 give each program groups of 5 and 3, and 2 and 2, sequences.
    model_cases = [
        (2, 3, 4, "wide", 2),
        (8, 3, 4, "wide", 2),
        (16, 3, 4, "wide", 2),
        (2, 3, 8, "wide", 2),
        (8, 3, 8, "wide", 2),
        (16, 3, 8, "wide", 2),
        (8, 1, 8, "wide", 2),
        (8, 3, 16, "saturated", 2),
        (16, 1, 16, "wide", 2),
    ]

    @pytest_parametrize(_PARAMS, small_cases, abbrevs=_ABBREVS)
    def test_kda_spec_verify(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        n_heads: int,
        window: int,
        decay: str,
        lnc: int,
    ):
        """New sequence with a NaN state, masked commit tokens, and the decay extremes."""
        _run(test_manager, platform_target, _generate_inputs(batch, n_heads, window, decay), lnc)

    @pytest_marks(["model"])
    @pytest_parametrize(_PARAMS, model_cases, abbrevs=_ABBREVS)
    def test_kda_spec_verify_model(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch: int,
        n_heads: int,
        window: int,
        decay: str,
        lnc: int,
    ):
        """Kimi-K3 per-rank shapes (H = 3, RW = 4 and 8) and RW or H at their extremes."""
        _run(test_manager, platform_target, _generate_inputs(batch, n_heads, window, decay), lnc)

    @pytest.mark.fast
    @pytest_parametrize(
        "case, error",
        [
            ("head_dim", "kda_spec_verify requires D == 128, got D=64"),
            ("rows", "kda_spec_verify requires RW * H <= 128, got RW=16, H=9"),
            ("flag_dtype", "has_initial_state dtype must be int32"),
        ],
    )
    def test_kda_spec_verify_invalid_inputs(
        self, test_manager: Orchestrator, platform_target: Platforms, case: str, error: str
    ):
        """Reject unsupported shapes and dtypes at trace time."""
        if case == "head_dim":
            inputs = _generate_inputs(2, 1, 2, "wide")
            for name in ("commit_k", "commit_v", "commit_g", "q", "k", "v", "g"):
                inputs[name] = np.ascontiguousarray(inputs[name][..., :64])
            inputs["state"] = np.ascontiguousarray(inputs["state"][..., :64, :64])
        elif case == "rows":
            inputs = _generate_inputs(2, 9, 16, "wide")
        else:
            inputs = _generate_inputs(2, 1, 2, "wide")
            inputs["has_initial_state"] = inputs["has_initial_state"].astype(np.float32)
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kda_spec_verify,
            kernel_input_generator=lambda _: inputs,
            trace_only=True,
        )
        with assert_negative_test_case(True, error):
            framework.run_test(test_config=None, compiler_args=CompilerArgs(platform_target=platform_target))
