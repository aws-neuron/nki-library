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
"""Tensors written to a directory, one file per tensor."""

import os
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np

from .persistent_input_cache import link_raw_memmap


def dump_tensors(
    target_directory: str,
    tensors: dict[str, Any],
    name_fn: Callable[[str], str],
    force_numpy_arrays: bool = False,
) -> dict[str, str]:
    """
    Dump tensors to target directory using provided naming function.

    For numpy arrays, saves as raw .bin files for neuron-explorer compatibility.
    """
    os.makedirs(target_directory, exist_ok=True)
    dumped_files = {}
    for name, value in tensors.items():
        if isinstance(value, np.ndarray):
            if force_numpy_arrays:
                file_name = name_fn(name) + ".npy"
                file_path = os.path.join(target_directory, file_name)
                np.save(file_path, value)
            else:
                # Save as raw binary for neuron-explorer
                file_name = name_fn(name) + ".bin"
                file_path = os.path.join(target_directory, file_name)
                if not link_raw_memmap(value, file_path):
                    with open(file_path, "wb") as f:
                        value.tofile(f)

            dumped_files[name] = file_path
        else:
            file_name = name_fn(name)
            file_path = os.path.join(target_directory, file_name)
            with open(file_path, "wb") as f:
                pickle.dump(value, f)
            dumped_files[name] = file_path
    return dumped_files
