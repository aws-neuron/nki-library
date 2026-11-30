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

"""Stable argsort subkernel built on the bitonic sort kernel, with data and indices in HBM or SBUF."""

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import get_lnc_shard
from ._bitonic_kv import kv_choice
from ._bitonic_lnc import program_info, shard, split_free
from ._bitonic_long import sort_long_rows, sort_route
from ._bitonic_plan import P_MAX, key_bits_of, plan_sort
from .bitonic_sort import _dtype_name, _sort_tiles


@nki.jit
def bitonic_argsort(data: nl.NkiTensor, descending: bool = False, output_in_sbuf: bool = False) -> nl.NkiTensor:
    """
    Stable argsort of every row of a tensor: the indices torch.sort(stable=True) returns.

    The interface of argsort_unstable, for calls from inside other kernels, without its length rule (any N that
    bitonic_sort accepts). The layout and method are bitonic_sort's. The kernel runs as one program (LNC=1) or two
    (LNC=2, data and indices in HBM), dividing the call as bitonic_sort does.

    Dimensions:
        R: Number of rows (any in HBM; 1 to 128 with data or indices in SBUF).
        N: Row length; float rows longer than 2**19, up to 2**23, sort as blocks merged through HBM
            (NeuronCore-v3 or later) and return their indices in HBM only.

    Args:
        data (nl.NkiTensor): [R, N] fp32, bf16, fp16 or int32 tensor in HBM, or in SBUF with row r on partition r;
            or [N] in HBM.
        descending (bool): Sort largest first. NaN counts as larger than every number.
        output_in_sbuf (bool): Return the indices in SBUF (row r on partition r) instead of HBM. They take 4N bytes
            per partition, and with data in SBUF the row's own elements as well; together these must fit
            nl.tile_size.sbuf_fmax_bytes (on trn2, N up to 53,246 for data in HBM, 26,623 for fp32 data in SBUF).
            Rows longer than 2**19 reject it.

    Returns:
        indices (nl.NkiTensor): [R, N] uint32, the input position of each sorted element. For [N] data they are [N]
            in HBM, or [1, N] in SBUF, as an SBUF tensor keeps its partition dim.

    Notes:
        - Equal keys keep their input order; -0.0 and +0.0 compare equal.
        - Rows that span partitions move through HBM when data or the output is in SBUF.

    Pseudocode:
        if data in SBUF and rows span partitions: data = copy of data in HBM
        indices = bitonic_sort(data, descending).indices (rows sorted, values not written)
        if output_in_sbuf: indices = copy of indices in SBUF
    """
    input_1d = len(data.shape) == 1
    if input_1d:
        data = data.reshape((1, data.shape[0]))
    kernel_assert(len(data.shape) == 2, f"bitonic_argsort expects [R, N] or [N] data, got shape {tuple(data.shape)}")
    num_rows, row_len = data.shape
    n_prgs, prg_id = program_info("bitonic_argsort")
    in_sbuf = data.buffer == nl.sbuf
    kernel_assert(
        n_prgs == 1 or not (in_sbuf or output_in_sbuf),
        f"bitonic_argsort: at LNC={n_prgs} the data and the indices must be in HBM, got data in "
        f"{'SBUF' if in_sbuf else 'HBM'} and output_in_sbuf={output_in_sbuf}",
    )
    kernel_assert(
        num_rows <= P_MAX or not (in_sbuf or output_in_sbuf),
        f"bitonic_argsort sorts at most {P_MAX} rows with data or indices in SBUF (one row per partition), got "
        f"{num_rows}",
    )
    dtype_name = _dtype_name(data.dtype)
    limit = nl.tile_size.sbuf_fmax_bytes
    long_rows = nisa.get_nc_version() >= nisa.nc_version.gen3
    reason, long_path = sort_route((num_rows, row_len), dtype_name, limit, False, long_rows, False)
    kernel_assert(reason is None, f"bitonic_argsort: {reason}")
    free = split_free((num_rows, row_len), dtype_name, n_prgs, False, False)
    if long_path or free:
        kernel_assert(not output_in_sbuf, "bitonic_argsort: rows longer than 2**19 return their indices in HBM")
        out_shape = (row_len,) if input_1d else (num_rows, row_len)
        indices = nl.ndarray(out_shape, dtype=nl.uint32, buffer=nl.shared_hbm, name="argsort_indices")
        target = indices.reshape((num_rows, row_len)).view(nl.int32)
        sort_long_rows(data, dtype_name, None, target, descending, programs=(n_prgs, prg_id), free=free)
        return indices
    if output_in_sbuf:
        # uint32 indices, next to an SBUF input, on the rows' partitions.
        need = 4 * row_len + (key_bits_of(dtype_name) // 8 * row_len if data.buffer == nl.sbuf else 0)
        kernel_assert(
            need <= limit,
            f"bitonic_argsort: indices in SBUF for rows of {row_len} need {need} B per partition, above the "
            f"{limit} B available; return them in HBM (output_in_sbuf=False)",
        )
    # A single short row at LNC=2 is sorted by program 0; program 1 has no rows.
    shard_rows, row0 = get_lnc_shard(num_rows)
    plan = plan_sort((max(shard_rows, 1), row_len), dtype_name, limit, kv=kv_choice())
    split = plan.row_partitions > 1

    rows = data
    if split and data.buffer == nl.sbuf:
        # Rows over partitions load from HBM.
        rows = nl.ndarray((num_rows, row_len), dtype=data.dtype, buffer=nl.private_hbm, name="argsort_rows")
        nisa.dma_copy(dst=rows, src=data)
    out_shape = (row_len,) if input_1d else (num_rows, row_len)
    if output_in_sbuf:
        indices = nl.ndarray((num_rows, row_len), dtype=nl.uint32, buffer=nl.sbuf, name="argsort_indices_sb")
        target = indices
        if split:
            target = nl.ndarray((num_rows, row_len), dtype=nl.uint32, buffer=nl.private_hbm, name="argsort_staged")
    else:
        indices = nl.ndarray(out_shape, dtype=nl.uint32, buffer=nl.shared_hbm, name="argsort_indices")
        target = indices.reshape((num_rows, row_len))
    if shard_rows > 0:
        _sort_tiles(
            shard(rows, n_prgs, row0, shard_rows), None, shard(target, n_prgs, row0, shard_rows), plan, descending, None
        )
    if not output_in_sbuf:
        return indices
    if split:
        nisa.dma_copy(dst=indices, src=target)
    # An SBUF tensor keeps its partition dim, so [N] data gets [1, N] indices.
    return indices
