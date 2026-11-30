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
"""Unit tests for profiler_tables.py: one Neuron Explorer table, single file or shards."""

from itertools import pairwise
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyarrow import fs as pa_fs

from ..utils.profiler_tables import ProfileTableError, profile_table_files, read_profile_table


def _pandas_read(path):
    """pandas' own read of a single file, by path, as read_parquet does (no Python file object,
    whose buffers pyarrow's read-ahead threads could release while pytest exits)."""
    return pd.read_parquet(path, filesystem=pa_fs.LocalFileSystem())


def _instruction_table():
    """An Instruction-like table: nullable int / string / bool columns, two pcores.

    compiler_pc is null only on pcore 1 rows and only in the first half, so a shard can
    hold no nulls in it while the whole table does (int64 vs float64 after pandas
    conversion). flag is a nullable bool (bool vs object).
    """
    n = 40
    return pa.table(
        {
            "pcore_idx": pa.array([i % 2 for i in range(n)], pa.int64()),
            "start_ts": pa.array(range(1000, 1000 + n), pa.int64()),
            "compiler_pc": pa.array([None if (i % 2 and i < n // 2) else i for i in range(n)], pa.int64()),
            "bir_id": pa.array([None if i % 7 == 0 else str(i) for i in range(n)], pa.string()),
            "flag": pa.array([None if i == 3 else bool(i % 3) for i in range(n)], pa.bool_()),
        }
    )


def _write_single(db, name, table):
    db.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, db / f"{name}.parquet")


def _write_shards(db, name, table, cuts):
    """Write table rows [cuts[k], cuts[k+1]) as <name>_<k>.parquet."""
    db.mkdir(parents=True, exist_ok=True)
    for k, (a, b) in enumerate(pairwise(cuts)):
        pq.write_table(table.slice(a, b - a), db / f"{name}_{k}.parquet")


def _on_pcore(p):
    return lambda df: df["pcore_idx"] == p


class TestProfileTableFiles:
    def test_single_file_layout(self, tmp_path):
        _write_single(tmp_path, "Instruction", _instruction_table())
        assert profile_table_files(tmp_path, "Instruction") == [tmp_path / "Instruction.parquet"]

    def test_shards_are_in_numeric_order(self, tmp_path):
        """Flow_10 comes after Flow_9, not after Flow_1."""
        table = _instruction_table()
        _write_shards(tmp_path, "Flow", table, list(range(0, 13)))
        names = [p.name for p in profile_table_files(tmp_path, "Flow")]
        assert names == [f"Flow_{k}.parquet" for k in range(12)]

    def test_absent_table_is_empty(self, tmp_path):
        _write_single(tmp_path, "Summary", _instruction_table())
        assert profile_table_files(tmp_path, "Instruction") == []
        assert profile_table_files(tmp_path / "missing", "Instruction") == []

    def test_no_false_matches(self, tmp_path):
        """Other tables, non-numeric suffixes, directories and stray files are not shards."""
        table = _instruction_table()
        _write_shards(tmp_path, "DmaPacketAggregated", table, [0, 10, 20])
        _write_single(tmp_path, "DmaPacket", table)
        (tmp_path / "DmaPacket_x.parquet").write_bytes(b"")
        (tmp_path / "DmaPacket_0_1.parquet").write_bytes(b"")
        (tmp_path / "DmaPacket_0.parquet.tmp").write_bytes(b"")
        (tmp_path / "XDmaPacket_0.parquet").write_bytes(b"")
        (tmp_path / "profiler_db_1").mkdir()
        assert profile_table_files(tmp_path, "DmaPacket") == [tmp_path / "DmaPacket.parquet"]
        assert [p.name for p in profile_table_files(tmp_path, "DmaPacketAggregated")] == [
            "DmaPacketAggregated_0.parquet",
            "DmaPacketAggregated_1.parquet",
        ]

    def test_directory_named_like_a_shard_is_ignored(self, tmp_path):
        (tmp_path / "Instruction_0.parquet").mkdir()
        assert profile_table_files(tmp_path, "Instruction") == []

    def test_both_layouts_present_is_an_error(self, tmp_path):
        """A non-empty Instruction.parquet beside the shards: either could be the table."""
        table = _instruction_table()
        _write_single(tmp_path, "Instruction", table)
        _write_shards(tmp_path, "Instruction", table, [0, 20, 40])
        with pytest.raises(ProfileTableError, match="both Instruction.parquet and 2"):
            profile_table_files(tmp_path, "Instruction")

    def test_empty_single_file_beside_shards_is_ignored(self, tmp_path):
        """A 0-byte file cannot be a Parquet table; read the shards beside it instead."""
        _write_shards(tmp_path, "Instruction", _instruction_table(), [0, 20, 40])
        (tmp_path / "Instruction.parquet").write_bytes(b"")
        assert profile_table_files(tmp_path, "Instruction") == [
            tmp_path / "Instruction_0.parquet",
            tmp_path / "Instruction_1.parquet",
        ]

    def test_empty_single_file_alone_is_still_the_table(self, tmp_path):
        """Without shards of its own table, a 0-byte Instruction.parquet is returned as before."""
        (tmp_path / "Instruction.parquet").write_bytes(b"")
        _write_shards(tmp_path, "InstructionX", _instruction_table(), [0, 40])  # another table's shard
        assert profile_table_files(tmp_path, "Instruction") == [tmp_path / "Instruction.parquet"]

    def test_empty_single_file_beside_a_duplicated_shard_number_is_an_error(self, tmp_path):
        (tmp_path / "Instruction.parquet").write_bytes(b"")
        for name in ["Instruction_1", "Instruction_01"]:
            pq.write_table(_instruction_table().slice(0, 5), tmp_path / f"{name}.parquet")
        with pytest.raises(ProfileTableError, match=r"numbered \[1, 1\]; two files are the same shard"):
            profile_table_files(tmp_path, "Instruction")

    def test_numbers_may_skip_and_need_not_start_at_0(self, tmp_path):
        """Explorer 2.34 writes no file for an empty partition, e.g. Flow_2 .. Flow_5 only."""
        table = _instruction_table()
        for k in (5, 2, 10, 3, 4):
            pq.write_table(table.slice(k, 1), tmp_path / f"Flow_{k}.parquet")
        names = [p.name for p in profile_table_files(tmp_path, "Flow")]
        assert names == [f"Flow_{k}.parquet" for k in (2, 3, 4, 5, 10)]

    def test_duplicated_shard_number_is_an_error(self, tmp_path):
        """Instruction_1 and Instruction_01 are both shard 1; reading both would repeat rows."""
        for name in ["Instruction_0", "Instruction_1", "Instruction_01"]:
            pq.write_table(_instruction_table().slice(0, 5), tmp_path / f"{name}.parquet")
        with pytest.raises(ProfileTableError, match=r"numbered \[0, 1, 1\]; two files are the same shard"):
            profile_table_files(tmp_path, "Instruction")


class TestReadProfileTable:
    @pytest.mark.parametrize(
        "cuts",
        [
            [0, 40],  # one shard: Instruction_0.parquet only
            [0, 7, 20, 21, 40],  # uneven, a 1-row shard
            [0, 20, 40],  # every compiler_pc null is in the first shard, none in the second
            list(range(0, 41, 3)) + [40],  # 14 shards, crosses Instruction_10
        ],
    )
    @pytest.mark.parametrize("pcore", [None, 0, 1])
    def test_shards_equal_single_file(self, tmp_path, cuts, pcore):
        """Same rows, dtypes, column order and index as reading the single file and filtering it."""
        table = _instruction_table()
        _write_single(tmp_path / "single", "Instruction", table)
        _write_shards(tmp_path / "sharded", "Instruction", table, cuts)
        row_filter = None if pcore is None else _on_pcore(pcore)

        full = _pandas_read(tmp_path / "single" / "Instruction.parquet")
        expected = full if row_filter is None else full[row_filter(full)]

        pd.testing.assert_frame_equal(read_profile_table(tmp_path / "single", "Instruction", row_filter), expected)
        pd.testing.assert_frame_equal(read_profile_table(tmp_path / "sharded", "Instruction", row_filter), expected)

    @pytest.mark.parametrize("pcore", [None, 0, 1])
    def test_real_234_layout_with_gaps(self, tmp_path, pcore):
        """The layout real Explorer 2.34 output has: DmaPacket_0 holds the pcore 0 rows and
        DmaPacket_3 the pcore 1 rows; partitions 1, 2, 4 and 5 were empty, so not written."""
        table = _instruction_table().sort_by("pcore_idx")
        _write_single(tmp_path / "single", "DmaPacket", table)
        sharded = tmp_path / "sharded"
        sharded.mkdir()
        pq.write_table(table.slice(0, 20), sharded / "DmaPacket_0.parquet")
        pq.write_table(table.slice(20, 20), sharded / "DmaPacket_3.parquet")
        row_filter = None if pcore is None else _on_pcore(pcore)

        full = _pandas_read(tmp_path / "single" / "DmaPacket.parquet")
        expected = full if row_filter is None else full[row_filter(full)]
        got = read_profile_table(sharded, "DmaPacket", row_filter)

        pd.testing.assert_frame_equal(got, expected)
        rows = range(40) if pcore is None else range(20 * pcore, 20 * pcore + 20)
        assert got.index.tolist() == list(rows)
        assert got["pcore_idx"].tolist() == [0 if i < 20 else 1 for i in rows]

    def test_shards_numbered_from_2_equal_single_file(self, tmp_path):
        """Flow_2 .. Flow_5 is the whole table."""
        table = _instruction_table()
        _write_single(tmp_path / "single", "Flow", table)
        sharded = tmp_path / "sharded"
        sharded.mkdir()
        for k, (a, b) in zip((2, 3, 4, 5), pairwise([0, 5, 17, 30, 40]), strict=True):
            pq.write_table(table.slice(a, b - a), sharded / f"Flow_{k}.parquet")
        pd.testing.assert_frame_equal(
            read_profile_table(sharded, "Flow"), _pandas_read(tmp_path / "single" / "Flow.parquet")
        )

    def test_filtered_out_shard_keeps_dtypes(self, tmp_path):
        """A shard with no kept rows still decides dtypes the way the whole table does."""
        table = _instruction_table().sort_by("pcore_idx")  # shard 0 = pcore 0, shard 1 = pcore 1
        _write_single(tmp_path / "single", "Instruction", table)
        _write_shards(tmp_path / "sharded", "Instruction", table, [0, 20, 40])
        full = _pandas_read(tmp_path / "single" / "Instruction.parquet")
        expected = full[full["pcore_idx"] == 0]
        got = read_profile_table(tmp_path / "sharded", "Instruction", _on_pcore(0))
        pd.testing.assert_frame_equal(got, expected)
        assert got["compiler_pc"].dtype == "float64"

    def test_absent_table_raises_with_both_names(self, tmp_path):
        tmp_path.joinpath("profiler_db").mkdir()
        with pytest.raises(FileNotFoundError, match=r"Instruction\.parquet and Instruction_<n>\.parquet"):
            read_profile_table(tmp_path / "profiler_db", "Instruction")

    @pytest.mark.parametrize("pcore", [None, 0, 1])
    def test_empty_single_file_beside_shards_reads_exactly_the_shards(self, tmp_path, pcore):
        """The 0-byte Instruction.parquet adds no rows: the result is the shards' rows, as
        when the shards are alone, which equals the single-file table."""
        table = _instruction_table()
        _write_single(tmp_path / "single", "Instruction", table)
        _write_shards(tmp_path / "sharded", "Instruction", table, [0, 7, 20, 40])
        (tmp_path / "sharded" / "Instruction.parquet").write_bytes(b"")
        row_filter = None if pcore is None else _on_pcore(pcore)

        full = _pandas_read(tmp_path / "single" / "Instruction.parquet")
        expected = full if row_filter is None else full[row_filter(full)]

        pd.testing.assert_frame_equal(read_profile_table(tmp_path / "sharded", "Instruction", row_filter), expected)


@pytest.mark.parametrize("layout", ["single", "sharded", "sharded beside a 0-byte single file"])
def test_every_read_hands_pyarrow_a_path(tmp_path, monkeypatch, layout):
    """pyarrow gets a str path and its own filesystem on every read of read_profile_table (the
    separated leg's read), never a Python file object, whose buffers pyarrow's read-ahead
    threads could release while the interpreter shuts down. A 0-byte single file beside the
    shards is never read."""
    if layout == "single":
        _write_single(tmp_path, "Instruction", _instruction_table())
    else:
        _write_shards(tmp_path, "Instruction", _instruction_table(), [0, 15, 40])
    if layout == "sharded beside a 0-byte single file":
        (tmp_path / "Instruction.parquet").write_bytes(b"")
    calls = []
    real = pq.read_table

    def spy(source, *args, **kwargs):
        calls.append((source, kwargs.get("filesystem")))
        return real(source, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", spy)

    read_profile_table(tmp_path, "Instruction", _on_pcore(0))

    assert len(calls) == len(profile_table_files(tmp_path, "Instruction"))
    assert all(isinstance(source, str) and isinstance(fs, pa_fs.LocalFileSystem) for source, fs in calls), calls
    if layout != "single":
        assert [Path(source).name for source, _ in calls] == ["Instruction_0.parquet", "Instruction_1.parquet"]
