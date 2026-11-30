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
"""The inputs of a kernel test: the files written for upload to the host and the arguments that name them to
neuron-explorer.

Each input array is written to a file in the target directory, which is uploaded to the work directory of the host,
and is named by its file name. The arguments that a bound fetched-weight store supplies are not written: they are named
by the absolute paths of the store's files on the host. The inputs of a collective test that come from a per-rank
generator are listed in a manifest of one line per rank, which ``MULTI_INPUT_ARG`` names.
"""

import logging
import os
from typing import Any

from .common_dataclasses import KernelArgs, PerRankLazyInputGenerator, normalize_kernel_input
from .fetched_weights import BoundStore, HostPath
from .tensor_files import dump_tensors

# Kernel input argument naming a manifest that lists the inputs of every rank, one row per rank.
MULTI_INPUT_ARG = "--multi-input"


def named_on_host(file_path: str) -> str:
    """Return how a neuron-explorer argument names the file at ``file_path``.

    The framework uploads the files it wrote to the work directory of the host, where neuron-explorer runs, so it
    names them by file name. A ``HostPath`` is the path of a file that is already on the host, such as a file of a
    fetched-weight store, and is named whole.
    """
    return file_path if isinstance(file_path, HostPath) else os.path.basename(file_path)


def format_kernel_input_args(kernel_args: KernelArgs, input_file_paths: dict[str, str]) -> str:
    """Format kernel input arguments for neuron-explorer command.

    A file that the framework wrote is named by its file name. A ``HostPath``, the path of a file of a
    fetched-weight store, is named by its absolute path.

    Args:
        kernel_args: Kernel arguments
        input_file_paths: Dict mapping arg names to file paths
            For single input: {"input": "/path/inp-input-000.bin", "weights": "/path/inp-weights-000.bin"}
            With a fetched-weight store: {"input": "/path/inp-input-000.bin", "weights": HostPath("/store/w.bin")}
            For per-rank inputs: {"--multi-input": "4rank_inputs.txt"}

    Returns:
        Formatted string for neuron-explorer command:
            For single input: "input inp-input-000.bin weights inp-weights-000.bin"
            With a fetched-weight store: "input inp-input-000.bin weights /store/w.bin"
            For per-rank inputs: "--multi-input 4rank_inputs.txt"
    """
    if kernel_args.kernel_input is None:
        return ""
    return " ".join(f"{arg_name} {named_on_host(file_path)}" for arg_name, file_path in input_file_paths.items())


def written_arguments(arguments: dict[str, Any], bound_store: BoundStore | None) -> dict[str, Any]:
    """Return the arguments that the framework writes for upload.

    These are all of ``arguments`` except those that the bound fetched-weight store ``bound_store`` supplies. The arrays
    given for those only stand in for the weights while the kernel is compiled, so they are never written.
    """
    if bound_store is None:
        return arguments
    stored = bound_store.argument_names
    return {name: value for name, value in arguments.items() if name not in stored}


def single_core_kernel_input(kernel_args: KernelArgs) -> dict[str, Any]:
    """Kernel inputs as a plain mapping, for paths that inspect a single core.

    Per-rank inputs are materialised for rank 0, the rank these paths look at.
    """
    return normalize_kernel_input(kernel_args.kernel_input)


def dump_kernel_inputs(
    target_directory: str, kernel_args: KernelArgs, bound_store: BoundStore | None
) -> dict[str, str]:
    """
    Dump kernel inputs to target directory.

    The arguments that the bound fetched-weight store ``bound_store`` supplies are not dumped. Their entries are the
    absolute host paths of the store's files.

    Returns:
        Dict mapping arg names to file paths.
        For single input: {"input": "/path/inp-input-000.bin", "weights": "/path/inp-weights-000.bin"}
        With a fetched-weight store: {"input": "/path/inp-input-000.bin", "weights": HostPath("/store/w.bin")}
        For per-rank inputs: {"--multi-input": "4rank_inputs.txt"}
    """
    if kernel_args.kernel_input is None:
        return {}

    if isinstance(kernel_args.kernel_input, PerRankLazyInputGenerator):
        return dump_per_rank_inputs(target_directory, kernel_args, bound_store)

    # Standard single-input case: {"input": "/path/inp-input-000.bin", ...}
    input_paths = dump_tensors(
        target_directory, written_arguments(kernel_args.kernel_input, bound_store), lambda name: f"inp-{name}-000"
    )
    if bound_store is not None:
        input_paths.update(bound_store.host_paths(0))
    return input_paths


def dump_per_rank_inputs(
    target_directory: str, kernel_args: KernelArgs, bound_store: BoundStore | None
) -> dict[str, str]:
    """
    Dump per-rank inputs and generate multi-input file for neuron-explorer.

    The --multi-input neuron-explorer flag is used for collectives with per-rank inputs.
    It specifies a file where each line provides inputs for one rank (line 1 = rank 0,
    line 2 = rank 1, etc.). Each line has space-separated pairs: "arg_name filename ..."

    Example 2rank_inputs.txt for 2 ranks with 'input' and 'replica_group' args:
        input inp-input-rank0.bin replica_group inp-replica_group-rank0.bin
        input inp-input-rank1.bin replica_group inp-replica_group-rank1.bin

    The arguments that the bound fetched-weight store ``bound_store`` supplies are not dumped. Each line names the
    absolute host path of that rank's file of the store instead:
        input inp-input-rank0.bin weights /store/rank000/w.bin
        input inp-input-rank1.bin weights /store/rank001/w.bin

    Returns:
        Dict with "--multi-input" key mapping to the multi-input filename.
        This gets formatted to "--multi-input 4rank_inputs.txt" by ``format_kernel_input_args``.
    """
    assert isinstance(kernel_args.kernel_input, PerRankLazyInputGenerator)
    num_ranks = kernel_args.inference_args.collective_ranks

    if source_directory := kernel_args.kernel_input.input_artifacts_directory:
        return reuse_per_rank_inputs(target_directory, source_directory, num_ranks)

    multi_input_lines = []

    for rank_id in range(num_ranks):
        rank_inputs = kernel_args.kernel_input.for_rank(rank_id)

        # Dump inputs for this rank with rank suffix
        rank_input_paths = dump_tensors(
            target_directory, written_arguments(rank_inputs, bound_store), lambda name, r=rank_id: f"inp-{name}-rank{r}"
        )
        if bound_store is not None:
            rank_input_paths.update(bound_store.host_paths(rank_id))

        # Build line for this rank: "arg_name filename arg_name filename ...", where a stored argument has its
        # host path in place of a file name
        line_parts = []
        for arg_name, file_path in rank_input_paths.items():
            line_parts.append(f"{arg_name} {named_on_host(file_path)}")
        multi_input_lines.append(" ".join(line_parts))

    # Write multi-input file
    multi_input_filename = f"{num_ranks}rank_inputs.txt"
    multi_input_file = os.path.join(target_directory, multi_input_filename)
    with open(multi_input_file, "w") as f:
        f.write("\n".join(multi_input_lines) + "\n")

    logging.info(f"Created multi-input file: {multi_input_file}")
    return {MULTI_INPUT_ARG: multi_input_filename}


def reuse_per_rank_inputs(
    target_directory: str,
    source_directory: str,
    num_ranks: int,
) -> dict[str, str]:
    """Reuse a prior profile's inputs without recreating FSx hard links."""
    source_directory = os.path.abspath(source_directory)
    source_manifest = os.path.join(source_directory, f"{num_ranks}rank_inputs.txt")
    with open(source_manifest) as f:
        source_lines = [line.strip() for line in f if line.strip()]
    if len(source_lines) != num_ranks:
        raise ValueError(
            f"Expected {num_ranks} entries in reused input manifest, got {len(source_lines)}: {source_manifest}"
        )

    output_lines = []
    for line in source_lines:
        parts = line.split()
        if len(parts) % 2:
            raise ValueError(f"Invalid reused input manifest line: {line}")
        for index in range(1, len(parts), 2):
            if not os.path.isabs(parts[index]):
                parts[index] = os.path.join(source_directory, parts[index])
        output_lines.append(" ".join(parts))

    output_filename = f"{num_ranks}rank_inputs.txt"
    output_manifest = os.path.join(target_directory, output_filename)
    with open(output_manifest, "w") as f:
        f.write("\n".join(output_lines) + "\n")
    logging.info("Reused per-rank inputs from %s", source_manifest)
    return {MULTI_INPUT_ARG: output_filename}
