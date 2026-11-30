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
"""
Public NKI simulation API integration for single-rank and multi-rank kernels.
"""

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from .common_dataclasses import (
    MUST_ALIAS_INPUT_SUFFIX,
    GoldenTensorMapping,
    KernelArgs,
    PerRankLazyInputGenerator,
    Platforms,
    normalize_golden_output,
    normalize_kernel_input,
    strip_must_alias_suffix,
)
from .simulation_constants import SIMULATION_RUN_ALL_ENV_VAR
from .simulation_xfails import SIMULATION_XFAIL_NODEIDS, SIMULATION_XFAIL_REASON

# Patterns to identify tests with large shapes that are slow on CPU simulation
_LARGE_SHAPE_PATTERNS = ("4096", "5120", "7168", "8192", "10240", "16384", "32768", "36864")

# nki reads the simulated hardware target from this variable; it ignores NKI_NC_VERSION.
_PLATFORM_TARGET_OVERRIDE_ENV_VAR = "NEURON_PLATFORM_TARGET_OVERRIDE"
# nki.multi_rank_simulate reads the LNC degree from this variable.
_LOGICAL_NC_CONFIG_ENV_VAR = "NEURON_LOGICAL_NC_CONFIG"


def skip_slow_simulation_tests(items, skip_marker):
    """Mark tests with large tensor shapes for skipping. Set NKILIB_SIMULATION_RUN_ALL=1 to run all."""
    if os.environ.get(SIMULATION_RUN_ALL_ENV_VAR) == "1":
        return
    for item in items:
        if item.get_closest_marker("slow_simulation") or any(pattern in item.name for pattern in _LARGE_SHAPE_PATTERNS):
            item.add_marker(skip_marker)


def apply_xfail_simulation(items):
    """Mark simulation-only failures as a non-strict ``xfail`` (simulation only).

    Two sources, both applied here so they only take effect in simulation mode (the
    caller runs only then) and are inert everywhere else, leaving hardware runs
    unaffected:

    * the ``xfail_simulation`` marker -- ``@pytest.mark.xfail_simulation(reason=...)``
      or per-param ``pytest.param(..., marks=pytest.mark.xfail_simulation(reason=...))``
      -- for a case an author tags inline; and
    * ``SIMULATION_XFAIL_NODEIDS`` (in ``simulation_xfails``) -- a central list of
      nodeids for generated / coverage-parametrized cases that cannot carry an inline
      marker on a single failing parametrization.

    A marked test still runs in the simulator but is not counted as a failure; an XPASS
    surfaces if the simulator/kernel later starts matching (``strict=False``), signalling
    the marker/entry can be removed. Unlike ``skip_simulation`` the test still executes.
    """
    for item in items:
        marker = item.get_closest_marker("xfail_simulation")
        if marker is not None:
            reason = marker.kwargs.get("reason") or "known simulation-only failure"
            item.add_marker(pytest.mark.xfail(reason=reason, strict=False))
        elif item.nodeid in SIMULATION_XFAIL_NODEIDS:
            item.add_marker(pytest.mark.xfail(reason=SIMULATION_XFAIL_REASON, strict=False))


def _reset_kernel_global_state():
    """Reset module-level globals that kernels use as singletons.

    On hardware each kernel invocation starts with fresh state, but in the
    simulator multiple tests run in the same process. This resets known globals
    so subsequent simulations don't hit stale-state assertions.
    """
    for mod in sys.modules.values():
        state = getattr(mod, "_state", None)
        if isinstance(state, dict) and "sbm" in state:
            state["sbm"] = None


@contextmanager
def _override_env_var(name: str, value: str) -> Iterator[None]:
    """Set ``name`` to ``value`` inside the block, then restore the previous setting."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


@contextmanager
def simulated_platform_target(platform_target: Platforms | None) -> Iterator[None]:
    """Make nki simulate ``platform_target`` inside the block, then restore the previous setting.

    Without ``NEURON_PLATFORM_TARGET_OVERRIDE``, nki simulates the host's target, or its newest
    target (trn3) on a host without Neuron devices. The override is set to the compile target,
    so trn3_a0 simulates trn3pre, the revision it compiles for. It is restored afterwards
    because an xdist worker runs tests for several platforms and tests calling
    ``nki.simulate`` directly expect nki's default. ``None`` changes nothing.
    """
    if platform_target is None:
        yield
        return
    with _override_env_var(_PLATFORM_TARGET_OVERRIDE_ENV_VAR, platform_target.get_compile_target()):
        yield


def _normalize_kernel_outputs(result: Any) -> list[Any]:
    if result is None:
        return []
    if isinstance(result, (list, tuple)):
        return list(result)
    return [result]


@dataclass(frozen=True)
class SimulatorOutputs:
    """Named outputs of a simulated kernel: one mapping from output name to array for each rank, in rank order.

    A single-rank run has one entry, whose outputs are dumped at the top of the inference artifact directory. A
    multi-rank run has one entry per rank, whose outputs are dumped in that rank's directory, as a capture with
    collectives saves them.
    """

    ranks: list[dict[str, np.ndarray]]

    @property
    def is_multi_rank(self) -> bool:
        return len(self.ranks) > 1

    @property
    def is_empty(self) -> bool:
        """Whether no rank returned an output."""
        return not any(self.ranks)


def simulate_kernel(kernel_func, kernel_input: dict, lnc_count: int, platform_target: Platforms | None) -> list:
    """Execute a single-rank kernel using ``nki.simulate``.

    ``platform_target`` selects the simulated hardware (see ``simulated_platform_target``);
    ``None`` keeps nki's default target.
    """
    import nki

    cleaned_input = strip_must_alias_suffix(kernel_input)
    try:
        with simulated_platform_target(platform_target):
            result = nki.simulate(kernel_func)[lnc_count](**cleaned_input)
    finally:
        # Reset module-level kernel state that persists across simulator invocations.
        # On hardware each kernel runs in a fresh context, but in the simulator
        # multiple tests may execute in the same Python process (pytest-xdist worker).
        _reset_kernel_global_state()

    return _normalize_kernel_outputs(result)


def _per_rank_kernel_inputs(
    kernel_input: dict[str, Any] | PerRankLazyInputGenerator | None, world_size: int
) -> list[dict[str, Any]]:
    """Each rank's kernel arguments, keyed by the kernel's parameter names, in rank order.

    A dict gives every rank the same arguments, as on hardware, where one input set is sent to every rank. An array
    passed for a ``.must_alias_input`` parameter is copied for each rank after the first that passes it: the simulator
    writes each rank's result into that array, so ranks sharing it would all hold the last rank's result. Other arrays
    are read-only and stay shared.
    """
    aliased: list[np.ndarray] = []
    per_rank = []
    for rank_id in range(world_size):
        rank_input = {}
        for name, value in normalize_kernel_input(kernel_input, rank_id).items():
            if name.endswith(MUST_ALIAS_INPUT_SUFFIX) and isinstance(value, np.ndarray):
                if any(np.may_share_memory(value, earlier) for earlier in aliased):
                    value = value.copy()
                aliased.append(value)
            rank_input[name] = value
        per_rank.append(strip_must_alias_suffix(rank_input))
    return per_rank


def simulate_multi_rank_kernel(
    kernel_func,
    kernel_input: dict[str, Any] | PerRankLazyInputGenerator | None,
    world_size: int,
    lnc_count: int,
    platform_target: Platforms | None,
) -> list[list[Any]]:
    """Execute a kernel for all ranks using ``nki.multi_rank_simulate`` and return each rank's outputs, in rank order.

    Every rank's arguments come from ``kernel_input`` (see ``_per_rank_kernel_inputs``). nki checks that every rank
    passes the same arguments: tensors of one shape and dtype, and equal non-tensor values. The LNC degree is set in
    ``NEURON_LOGICAL_NC_CONFIG`` for the call, and ``platform_target`` selects the simulated hardware, as for
    ``simulate_kernel``; both variables are restored afterwards.

    Raises:
        RuntimeError: nki returned a result count other than ``world_size``.
    """
    import nki

    per_rank_inputs = [((), rank_input) for rank_input in _per_rank_kernel_inputs(kernel_input, world_size)]
    try:
        with (
            simulated_platform_target(platform_target),
            _override_env_var(_LOGICAL_NC_CONFIG_ENV_VAR, str(lnc_count)),
        ):
            results = nki.multi_rank_simulate(kernel_func, world_size=world_size, per_rank_inputs=per_rank_inputs)
    finally:
        _reset_kernel_global_state()

    if len(results) != world_size:
        raise RuntimeError(f"nki.multi_rank_simulate returned {len(results)} results for {world_size} ranks")
    return [_normalize_kernel_outputs(result) for result in results]


def _name_kernel_outputs(
    kernel_outputs: list[Any],
    output_names: list[str],
    rank_id: int | None = None,
) -> dict[str, np.ndarray]:
    # Drop positional None outputs, mirroring hardware: a kernel may return None for an
    # unused positional output (e.g. QKV KV-only projection returns q_tensor_hbm=None when
    # q_dim==0), and neuron-explorer simply does not dump a None output. The remaining
    # outputs then align positionally with the golden/descriptor keys.
    kernel_outputs = [o for o in kernel_outputs if o is not None]

    if len(kernel_outputs) != len(output_names):
        rank_prefix = f"Rank {rank_id} " if rank_id is not None else ""
        raise RuntimeError(
            f"{rank_prefix}kernel returned {len(kernel_outputs)} outputs but expected {len(output_names)}. "
            f"Got: {[type(o).__name__ for o in kernel_outputs]}, Expected names: {output_names}"
        )

    # Return the kernel outputs in their native dtype, mirroring the hardware path:
    # neuron-explorer dumps the device output's raw bytes and lets the validator apply
    # the readback dtype. We do NOT pre-cast to the golden dtype here -- value-casting
    # would crash on packed x4 dtypes (e.g. float8_e4m3fn_x4), which can only be
    # bit-reinterpreted, and is unnecessary since the same OutputValidator runs
    # downstream on the dumped sim outputs and already handles dtype reconciliation.
    return {name: np.asarray(output) for name, output in zip(output_names, kernel_outputs, strict=True)}


def run_simulator_inference(kernel_under_test: KernelArgs) -> SimulatorOutputs:
    """Run a kernel in the NKI simulator, through ``nki.multi_rank_simulate`` for a test with collective ranks and
    ``nki.simulate`` otherwise, and return its named outputs."""
    if kernel_under_test.validation_args is None:
        raise ValueError("Simulation mode requires validation_args to verify outputs")

    golden_output = kernel_under_test.validation_args.golden_output
    golden_tensors: GoldenTensorMapping = normalize_golden_output(golden_output)
    output_names: list[str] = list(golden_tensors.keys())

    world_size = kernel_under_test.inference_args.collective_ranks
    lnc_count = kernel_under_test.compiler_input.logical_nc_config
    platform_target = kernel_under_test.compiler_input.platform_target

    if world_size > 1:
        logging.info("Running %d ranks via nki.multi_rank_simulate", world_size)
        rank_outputs = simulate_multi_rank_kernel(
            kernel_under_test.kernel_func,
            kernel_under_test.kernel_input,
            world_size,
            lnc_count,
            platform_target=platform_target,
        )
        return SimulatorOutputs(
            [_name_kernel_outputs(outputs, output_names, rank_id) for rank_id, outputs in enumerate(rank_outputs)]
        )
    else:
        logging.info("Running kernel via nki.simulate")
        kernel_outputs = simulate_kernel(
            kernel_under_test.kernel_func,
            normalize_kernel_input(kernel_under_test.kernel_input),
            lnc_count,
            platform_target=platform_target,
        )
        return SimulatorOutputs([_name_kernel_outputs(kernel_outputs, output_names)])
