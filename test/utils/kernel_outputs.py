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
"""The outputs of a kernel test as a capture saves them: under which names, in which directories and for which
executions.

The compiled kernel names an output written in place over an input after that input, and every other output after its
Python name. A capture with collectives saves each rank's outputs in a directory of that rank. A capture saves the
outputs of its last execution only, unless its executions are compared for determinism or each is profiled.
"""

import os
from collections.abc import Mapping, Sequence

from .common_dataclasses import InferenceArgs
from .inference_execution import RANK_OUTPUT_DIRECTORY_PREFIX


def neff_output_names(output_names: Sequence[str], input_output_aliases: Mapping[int, str] | None) -> list[str]:
    """Names the compiled kernel gives its outputs, in output order.

    An output aliased to an input keeps that input's name; every other output keeps its Python name.
    """
    aliases = input_output_aliases or {}
    return [aliases.get(index, python_name) for index, python_name in enumerate(output_names)]


def rank_output_dirs(artifact_path: str) -> list[str]:
    """Paths of the rank output directories in ``artifact_path``, in name order; none when it is not a directory."""
    if not os.path.isdir(artifact_path):
        return []
    return sorted(
        entry.path
        for entry in os.scandir(artifact_path)
        if entry.is_dir() and entry.name.startswith(RANK_OUTPUT_DIRECTORY_PREFIX)
    )


def saves_all_outputs(inference_args: InferenceArgs) -> bool:
    """Whether a capture of ``inference_args`` saves the outputs of every execution rather than only the last's: when
    the executions are compared for determinism or every one of them is profiled."""
    return inference_args.enable_determinism_check or inference_args.profile_all_runs
