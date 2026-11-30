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
"""Read one table of a Neuron Explorer ``profiler_db/`` parquet folder.

Neuron Explorer writes each table either as one file, ``<Table>.parquet`` (2.33 and
earlier), or as numbered storage shards of that one table, ``<Table>_<n>.parquet`` (2.34:
Instruction, DmaPacket, Flow, HbmUsage, ...). The shard number is not an iteration;
Explorer's own reader unions the shards into one table. This module does the same, in
numeric shard order (``Flow_10`` after ``Flow_9``). Explorer writes no file for an empty
partition, so the numbers may skip and need not start at 0: ``DmaPacket_0`` (pcore 0
rows) and ``DmaPacket_3`` (pcore 1 rows) is a whole table, and so is ``Flow_2`` ..
``Flow_5``. Names alone therefore cannot reveal a genuinely missing shard.

A 0-byte ``<Table>.parquet`` beside that table's shards is ignored. A non-empty
single file beside shards is ambiguous and rejected.
"""

import re
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd


class ProfileTableError(ValueError):
    """The files of a profile table are present but do not form one readable table."""


def profile_table_files(profiler_db, table: str) -> list[Path]:
    """Return the files holding ``table`` in ``profiler_db``, in union order.

    ``[<table>.parquet]`` for the single-file layout, every ``<table>_<n>.parquet`` in
    numeric order of n for the sharded one (the numbers may skip), ``[]`` when neither
    exists. Only regular files directly in ``profiler_db`` count, and a shard name is
    ``<table>_`` followed by digits only, so ``profiler_db_<i>/`` directories and other
    tables (``DmaPacket`` vs ``DmaPacketAggregated_0``) never match.

    A 0-byte ``<table>.parquet`` beside the shards is not a table (see the module
    docstring) and is left out; alone, it is returned as the single-file layout, as any
    ``<table>.parquet`` is.

    Raises ProfileTableError when a non-empty ``<table>.parquet`` sits beside the shards, or
    when two files carry the same shard number (``<table>_1`` and ``<table>_01``), which
    would repeat rows.
    """
    profiler_db = Path(profiler_db)
    single = profiler_db / f"{table}.parquet"
    shard_name = re.compile(re.escape(table) + r"_(\d+)\.parquet")
    shards = []
    if profiler_db.is_dir():
        for entry in profiler_db.iterdir():
            match = shard_name.fullmatch(entry.name)
            if match and entry.is_file():
                shards.append((int(match.group(1)), entry))
    shards.sort(key=lambda numbered: numbered[0])

    if single.is_file():
        if not shards:
            return [single]
        # A 0-byte file cannot be a parquet table (one begins and ends with PAR1): the shards are the table.
        if single.stat().st_size != 0:
            raise ProfileTableError(
                f"{profiler_db} holds both {single.name} and {len(shards)} {table}_<n>.parquet shards; "
                "cannot tell which is the table"
            )
    numbers = [number for number, _ in shards]
    if len(set(numbers)) != len(numbers):
        raise ProfileTableError(f"{table} shards in {profiler_db} are numbered {numbers}; two files are the same shard")
    return [path for _, path in shards]


def read_parquet(path) -> pd.DataFrame:
    """``pd.read_parquet(path)``, with pyarrow opening the file itself.

    Given a local path, pandas opens the file in Python and hands pyarrow the file object,
    so pyarrow's read-ahead threads hold Python-owned buffers. A thread that releases the
    last one while the interpreter is shutting down cannot take the GIL: CPython ends the
    thread inside a destructor, and ``std::terminate`` aborts the process (exit 134) after
    its work is done. That happens on CPython 3.12 with pyarrow 18. With pyarrow's own
    filesystem, pyarrow opens and reads the file natively, and pandas builds the same
    DataFrame. pandas' pyarrow engine passes ``filesystem`` through from pandas 1.3 on.
    """
    from pyarrow import fs  # pandas' parquet engine, imported where it is used, as pandas does

    return pd.read_parquet(path, filesystem=fs.LocalFileSystem())


def read_profile_table(
    profiler_db,
    table: str,
    row_filter: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
) -> pd.DataFrame:
    """Read ``table`` from ``profiler_db`` as one DataFrame, single file or shards.

    ``row_filter(df)`` returns a boolean mask of the rows to keep. On the sharded layout
    it is applied to each shard as it is read, so the rows it drops are freed shard by
    shard and the whole table is never in memory at once. The final ``pd.concat`` holds the
    kept pieces and the result together, about twice the kept rows; the single-file path
    holds the whole table. Each shard is read with ``read_parquet`` exactly as the single
    file is, and the index is the row's position in the unioned table, so the result
    equals reading the single-file layout and then filtering it.

    Raises FileNotFoundError when the table is in neither layout, ProfileTableError when
    its files do not form one table (see profile_table_files).
    """
    files = profile_table_files(profiler_db, table)
    if not files:
        raise FileNotFoundError(
            f"No {table} table in {profiler_db} (looked for {table}.parquet and {table}_<n>.parquet)"
        )
    if len(files) == 1 and files[0].name == f"{table}.parquet":
        df = read_parquet(files[0])
        return df[row_filter(df)] if row_filter is not None else df

    pieces = []
    offset = 0
    for path in files:
        shard = read_parquet(path)
        rows = len(shard)
        shard.index = pd.RangeIndex(offset, offset + rows)
        offset += rows
        pieces.append(shard[row_filter(shard)] if row_filter is not None else shard)
    return pd.concat(pieces)


def read_profile_summary(profiler_db) -> dict[str, Any]:
    """Read the whole-profile Summary row, normalizing Parquet nulls to None.

    Each capture is exported separately. Refuse an empty or ambiguous summary
    rather than silently selecting an arbitrary row for the performance metrics.
    """
    df = read_profile_table(profiler_db, "Summary")
    if len(df) != 1:
        raise ProfileTableError(f"Expected one Summary row in {profiler_db}, found {len(df)}")
    row = df.astype(object).iloc[0]
    return row.where(row.notna(), None).to_dict()
