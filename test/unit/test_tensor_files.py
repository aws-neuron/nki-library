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
"""Tensors written to a directory, one file per tensor, each file named from its tensor's name: an array as its raw
bytes, or as a ``.npy`` file when asked, and any other value pickled."""

import os
import pickle

import numpy as np
import pytest

from test.utils.tensor_files import dump_tensors


def _input_file(name: str) -> str:
    """The file name of the input ``name``, without its extension."""
    return f"inp-{name}-000"


class TestDumpTensors:
    def test_an_array_is_written_as_its_raw_bytes(self, tmp_path):
        value = np.arange(6, dtype=np.float16).reshape(2, 3)

        paths = dump_tensors(str(tmp_path), {"x": value}, _input_file)

        assert paths == {"x": str(tmp_path / "inp-x-000.bin")}
        assert (tmp_path / "inp-x-000.bin").read_bytes() == value.tobytes()

    def test_an_array_is_written_as_a_npy_file_when_asked(self, tmp_path):
        value = np.arange(6, dtype=np.float16).reshape(2, 3)

        paths = dump_tensors(str(tmp_path), {"x": value}, lambda name: f"value_{name}", force_numpy_arrays=True)

        assert paths == {"x": str(tmp_path / "value_x.npy")}
        np.testing.assert_array_equal(np.load(paths["x"]), value, strict=True)

    @pytest.mark.parametrize("force_numpy_arrays", [False, True], ids=["raw arrays", "npy arrays"])
    def test_a_value_that_is_not_an_array_is_pickled_under_its_bare_file_name(self, tmp_path, force_numpy_arrays):
        paths = dump_tensors(str(tmp_path), {"G": 8}, _input_file, force_numpy_arrays=force_numpy_arrays)

        assert paths == {"G": str(tmp_path / "inp-G-000")}
        with open(paths["G"], "rb") as f:
            assert pickle.load(f) == 8

    def test_a_memory_map_of_a_whole_raw_file_is_linked_rather_than_copied(self, tmp_path):
        source = tmp_path / "cached.bin"
        np.arange(4, dtype=np.int32).tofile(source)
        value = np.memmap(source, dtype=np.int32, mode="r", shape=(4,))

        paths = dump_tensors(str(tmp_path / "inputs"), {"x": value}, _input_file)

        assert paths == {"x": str(tmp_path / "inputs" / "inp-x-000.bin")}
        assert os.path.samefile(paths["x"], source)

    def test_writes_one_file_per_tensor_into_a_directory_it_creates(self, tmp_path):
        target = tmp_path / "artifacts" / "nc00" / "sg00"

        paths = dump_tensors(str(target), {"x": np.zeros(2, np.float32), "G": 8}, _input_file)

        assert paths == {"x": str(target / "inp-x-000.bin"), "G": str(target / "inp-G-000")}
        assert sorted(os.listdir(target)) == ["inp-G-000", "inp-x-000.bin"]
