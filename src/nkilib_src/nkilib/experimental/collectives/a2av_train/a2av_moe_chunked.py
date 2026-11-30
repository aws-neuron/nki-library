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
"""Chunked expert-parallel MoE: dispatch, packed BWMM and combine in rounds of one device loop.

A round sends at most a fixed number of rows to each (destination, local expert), so every
receive buffer is sized by the per-round capacity, not by the dropless worst case. Rows that do
not fit go in a later round. The rounds run in one ``nl.fori_loop`` whose trip count is a device
scalar, so the compiled kernel and its memory do not depend on the number of rounds. Each round
runs one packed multi-expert BWMM call over the whole receive buffer, in place, with per-block
tables (expert, first row and valid rows of each block).

Runtime requirement: collectives inside ``nl.fori_loop`` repeat only when the Neuron runtime runs
with ``NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1``. Without it the second round hangs.

No write-only HBM buffers: neuronx-cc can place an HBM buffer that is written and never read at
the address of a buffer that is live while it is written, and the writes then clobber the live
buffer (an unused affinity gradient once corrupted the first rows of a row gradient this way). So
every HBM output these kernels do not consume (the dispatch metadata, counts, layout and unused
regroup indices) gets one read (``_keep_live``) after its last write, ``permute_a2av`` reads its
NLE > 1 rendezvous buffer (``read_ready_gate=True``), and the BWMM calls run without affinities
(no affinity gradient). The backward's recomputed expert output has a reader: it is combined and
returned.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup
from nki.isa.constants import oob_mode

from ....core.utils.common_types import ActFnType
from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import div_ceil
from ...moe.bwd.bwmm_bwd_packed import blockwise_mm_bwd_packed
from ...moe.bwd.moe_bwd_parameters import ClampLimits
from ...moe.forward.bwmm_shard_on_I_packed import blockwise_mm_shard_on_I_packed
from .a2av_moe_chunked_tables import packed_num_blocks
from .a2av_train_utils import _LNC2_CORE_IDS
from .permute_a2av import permute_a2av
from .unpermute_a2av import unpermute_a2av

_TILE_SIZE = 128


def _table_row(table: nl.NkiTensor, round_idx, start: int = 0, size: int = None) -> nl.NkiTensor:
    """Columns ``[start, start + size)`` of row ``round_idx`` of a ``[R_max, W]`` HBM table."""
    width = table.shape[1]
    size = width - start if size is None else size
    return table.ap(pattern=[[width, 1], [1, size]], offset=start, scalar_offset=round_idx, indirect_dim=0)


def _copy_round_row(dst: nl.NkiTensor, table: nl.NkiTensor, round_idx, program_id: int, start: int = 0) -> None:
    """Copy ``dst.size`` columns of row ``round_idx`` of a ``[R_max, W]`` table into ``dst``."""
    size = dst.shape[0] * dst.shape[1]
    if program_id == 0:
        nisa.dma_copy(dst=dst.reshape((1, size)), src=_table_row(table, round_idx, start, size))
    nisa.core_barrier(dst, _LNC2_CORE_IDS)


def _load_reg(table: nl.NkiTensor, round_idx, column: int):
    """Register holding ``table[round_idx, column]``."""
    value_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=value_sb, src=_table_row(table, round_idx, column, 1))
    reg = nisa.register_alloc()
    nisa.register_load(reg, value_sb)
    return reg


def _indexed_row_copy(
    dst: nl.NkiTensor, src: nl.NkiTensor, indices: nl.NkiTensor, count_reg, cols: int, col_offset: int
) -> None:
    """``dst[indices[k]] = src[indices[k]]`` for ``k < count``; out-of-range indices are skipped.

    Each program copies its own column slice ``[col_offset, col_offset + cols)``.
    """
    hidden = dst.shape[1]
    pattern = [[hidden, _TILE_SIZE], [1, cols]]

    def tile(row_start):
        tile_indices = nl.ndarray((_TILE_SIZE, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=tile_indices,
            src=indices.ap(pattern=[[1, _TILE_SIZE], [1, 1]], offset=0, scalar_offset=row_start, indirect_dim=0),
        )
        rows_sb = nl.ndarray((_TILE_SIZE, cols), dtype=src.dtype, buffer=nl.sbuf)
        # Define the whole tile: a tile that only a skipping DMA defines cannot spill in a loop.
        nisa.memset(dst=rows_sb, value=0)
        src_rows = src.ap(pattern=pattern, offset=col_offset, vector_offset=tile_indices, indirect_dim=0)
        nisa.dma_copy(dst=rows_sb, src=src_rows, oob_mode=oob_mode.skip)
        dst_rows = dst.ap(pattern=pattern, offset=col_offset, vector_offset=tile_indices, indirect_dim=0)
        nisa.dma_copy(dst=dst_rows, src=rows_sb, oob_mode=oob_mode.skip)

    nl.fori_loop(0, count_reg, tile, step=_TILE_SIZE)
    nisa.core_barrier(dst, _LNC2_CORE_IDS)


def _fill_rows(dst: nl.NkiTensor, value: float, program_id: int, num_programs: int) -> None:
    """Set every element of a ``[R, W]`` HBM tensor to ``value``, rows split across programs."""
    rows, width = dst.shape
    fill_sb = nl.ndarray((_TILE_SIZE, width), dtype=dst.dtype, buffer=nl.sbuf)
    nisa.memset(dst=fill_sb, value=value)
    for tile_idx in nl.affine_range(div_ceil(rows, _TILE_SIZE)):
        if tile_idx % num_programs == program_id:
            start = tile_idx * _TILE_SIZE
            end = min(start + _TILE_SIZE, rows)
            nisa.dma_copy(dst=dst[start:end, :], src=fill_sb[: end - start, :])
    nisa.core_barrier(dst, _LNC2_CORE_IDS)


def _keep_live(*buffers: nl.NkiTensor) -> None:
    """Read the first row of each unconsumed HBM output after its last write.

    A written HBM buffer with no reader can be placed over a live buffer (see the module
    docstring); one read gives it a live range that covers its writes. Each read depends on a
    core barrier on the buffer, which follows every earlier write to it on both cores.
    """
    for buffer in buffers:
        view = buffer.reshape((buffer.shape[0], 1)) if len(buffer.shape) == 1 else buffer
        written = nisa.core_barrier(buffer, _LNC2_CORE_IDS)
        sink = nl.ndarray((1, view.shape[1]), dtype=view.dtype, buffer=nl.sbuf)
        read = nisa.dma_copy(dst=sink, src=view[0:1, :])
        read.depends_on(written)


def _accumulate_fp32(acc: nl.NkiTensor, row_start: int, grad: nl.NkiTensor, program_id: int, num_programs: int):
    """``acc[row_start : row_start + R, :] += grad`` for an fp32 ``[R, W]`` gradient."""
    rows, width = grad.shape
    for tile_idx in nl.affine_range(div_ceil(rows, _TILE_SIZE)):
        if tile_idx % num_programs == program_id:
            start = tile_idx * _TILE_SIZE
            n = min(_TILE_SIZE, rows - start)
            acc_sb = nl.ndarray((_TILE_SIZE, width), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=acc_sb[:n, :], src=acc[row_start + start : row_start + start + n, :])
            grad_sb = nl.ndarray((_TILE_SIZE, width), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=grad_sb[:n, :], src=grad[start : start + n, :])
            nisa.tensor_tensor(dst=acc_sb[:n, :], data1=acc_sb[:n, :], data2=grad_sb[:n, :], op=nl.add)
            nisa.dma_copy(dst=acc[row_start + start : row_start + start + n, :], src=acc_sb[:n, :])
    nisa.core_barrier(acc, _LNC2_CORE_IDS)


def _expert_math(
    activation_function,
    gate_and_up_proj_bias,
    down_proj_bias,
    gate_clamp_upper_limit,
    gate_clamp_lower_limit,
    up_clamp_lower_limit,
    up_clamp_upper_limit,
):
    """The packed BWMM forward's expert kwargs, and the backward's ``ClampLimits`` (or None).

    The defaults (SiLU, no biases, no clamps) are the Qwen3 expert; GPT-OSS passes Swish, both
    biases and the gate/up clamps. The packed forward checks them. Only the forward reads the
    biases: the backward reads the biased, clamped projections from its checkpoint.
    """
    fwd_kwargs = {
        "activation_function": activation_function,
        "gate_and_up_proj_bias": gate_and_up_proj_bias,
        "down_proj_bias": down_proj_bias,
        "gate_clamp_upper_limit": gate_clamp_upper_limit,
        "gate_clamp_lower_limit": gate_clamp_lower_limit,
        "up_clamp_lower_limit": up_clamp_lower_limit,
        "up_clamp_upper_limit": up_clamp_upper_limit,
    }
    clamps = (gate_clamp_upper_limit, gate_clamp_lower_limit, up_clamp_lower_limit, up_clamp_upper_limit)
    if all(c is None for c in clamps):
        return fwd_kwargs, None
    return fwd_kwargs, ClampLimits(
        non_linear_clamp_upper_limit=gate_clamp_upper_limit,
        non_linear_clamp_lower_limit=gate_clamp_lower_limit,
        linear_clamp_lower_limit=up_clamp_lower_limit,
        linear_clamp_upper_limit=up_clamp_upper_limit,
    )


class _ChunkedPlan:
    """Shapes, checks, flattened table views and per-round scratch shared by both kernels."""

    def __init__(
        self,
        routed_input,
        gate_up_proj_weight,
        down_proj_weight,
        num_rounds,
        round_send_counts,
        round_source_indices,
        round_send_lengths,
        round_send_rank_counts,
        round_recv_rank_counts,
        round_combine_rows,
        round_block_expert,
        round_block_row_start,
        round_block_valid_rows,
        round_active_blocks,
        recv_capacity,
        block_size,
        replica_group,
        name_prefix,
    ):
        N, H = routed_input.shape
        self.replica_group = replica_group
        R_max, EP, NLE = round_send_counts.shape
        _, _, _, I_TP = gate_up_proj_weight.shape
        self.N, self.H, self.R_max, self.EP, self.NLE, self.I_TP = N, H, R_max, EP, NLE, I_TP
        self.recv_capacity, self.block_size, self.name_prefix = recv_capacity, block_size, name_prefix
        self.num_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
        self.program_id = nl.program_id(axis=0) if nl.program_ndim() != 0 else 0
        B = block_size
        NB = packed_num_blocks(recv_capacity, B, NLE)
        self.num_blocks = NB
        kernel_assert(N % _TILE_SIZE == 0, f"N must be a multiple of {_TILE_SIZE}, got {N}")
        kernel_assert(H % self.num_programs == 0, f"H={H} must split across {self.num_programs} programs")
        kernel_assert(recv_capacity % B == 0, f"recv_capacity={recv_capacity} must be a multiple of block_size={B}")
        kernel_assert(
            gate_up_proj_weight.shape == (NLE, H, 2, I_TP) and down_proj_weight.shape == (NLE, I_TP, H),
            "weights must be gate_up [NLE, H, 2, I] and down [NLE, I, H]",
        )
        for name, table, shape in (
            ("round_send_counts", round_send_counts, (R_max, EP, NLE)),
            ("round_source_indices", round_source_indices, (R_max, N)),
            ("round_send_lengths", round_send_lengths, (R_max,)),
            ("round_send_rank_counts", round_send_rank_counts, (R_max, 1, EP)),
            ("round_recv_rank_counts", round_recv_rank_counts, (R_max, 1, EP)),
            ("round_combine_rows", round_combine_rows, (R_max, N)),
            ("round_block_expert", round_block_expert, (R_max, NB, 1)),
            ("round_block_row_start", round_block_row_start, (R_max, NB, 1)),
            ("round_block_valid_rows", round_block_valid_rows, (R_max, NB, 1)),
            ("round_active_blocks", round_active_blocks, (R_max, 1, 1)),
            ("num_rounds", num_rounds, (1, 1)),
        ):
            kernel_assert(tuple(table.shape) == shape, f"{name} must be {shape}, got {tuple(table.shape)}")
            kernel_assert(table.dtype == nl.int32, f"{name} must be int32")
        self.cols = H // self.num_programs
        self.col_offset = self.program_id * self.cols

        # Tables as [R_max, W] views.
        self.send_counts_t = round_send_counts.reshape((R_max, EP * NLE))
        self.source_indices_t = round_source_indices
        self.send_lengths_t = round_send_lengths.reshape((R_max, 1))
        self.send_rank_t = round_send_rank_counts.reshape((R_max, EP))
        self.recv_rank_t = round_recv_rank_counts.reshape((R_max, EP))
        self.combine_rows_t = round_combine_rows
        self.block_expert_t = round_block_expert.reshape((R_max, NB))
        self.block_row_start_t = round_block_row_start.reshape((R_max, NB))
        self.block_valid_rows_t = round_block_valid_rows.reshape((R_max, NB))
        self.active_blocks_t = round_active_blocks.reshape((R_max, 1))

        # Per-round scratch, allocated once and refilled each round. CoreBarrier needs 2-D shapes.
        p = name_prefix
        self.indices_2d = nl.ndarray((N, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=f"{p}chunked_indices")
        self.combine_rows = nl.ndarray((N, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=f"{p}chunked_combine_rows")
        self.send_counts = nl.ndarray((EP, NLE), dtype=nl.int32, buffer=nl.shared_hbm, name=f"{p}chunked_send_counts")
        self.send_rank = nl.ndarray((1, EP), dtype=nl.int32, buffer=nl.shared_hbm, name=f"{p}chunked_send_rank")
        self.recv_rank = nl.ndarray((1, EP), dtype=nl.int32, buffer=nl.shared_hbm, name=f"{p}chunked_recv_rank")
        self.block_expert = nl.ndarray((NB, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=f"{p}chunked_block_expert")
        self.block_row_start = nl.ndarray(
            (NB, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=f"{p}chunked_block_row_start"
        )
        self.block_valid_rows = nl.ndarray(
            (NB, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=f"{p}chunked_block_valid_rows"
        )
        self.active_blocks = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=f"{p}chunked_active_blocks")

    def load_round(self, i):
        """Copy round ``i`` of every table into the scratch; return the send-length register."""
        pid = self.program_id
        _copy_round_row(self.indices_2d, self.source_indices_t, i, pid)
        _copy_round_row(self.combine_rows, self.combine_rows_t, i, pid)
        _copy_round_row(self.send_counts, self.send_counts_t, i, pid)
        _copy_round_row(self.send_rank, self.send_rank_t, i, pid)
        _copy_round_row(self.recv_rank, self.recv_rank_t, i, pid)
        _copy_round_row(self.block_expert, self.block_expert_t, i, pid)
        _copy_round_row(self.block_row_start, self.block_row_start_t, i, pid)
        _copy_round_row(self.block_valid_rows, self.block_valid_rows_t, i, pid)
        _copy_round_row(self.active_blocks, self.active_blocks_t, i, pid)
        return _load_reg(self.send_lengths_t, i, 0)

    def block_tables(self):
        """The round's tables as keyword arguments of the packed BWMM kernels."""
        return {
            "packed_valid_token_count": self.block_valid_rows,
            "packed_active_block_count": self.active_blocks,
            "packed_block_expert": self.block_expert,
            "packed_block_row_start": self.block_row_start,
        }

    def dispatch(self, rows, tag, regroup=None):
        """``permute_a2av`` of ``rows`` with this round's counts.

        With NLE > 1, ``regroup`` (the regroup indices of an earlier dispatch with the same
        counts) replaces building the permutation. Returns the received rows and, when NLE > 1
        and no ``regroup`` was given, the regroup indices (else None). The other outputs are
        kept live (see ``_keep_live``).
        """
        reuse = regroup is not None and self.NLE > 1
        # TODO(perf): with NLE == 1, graph_owned_buffers=True would receive straight into the
        # returned buffer and skip the staging copy; it needs an aligned capacity and has not
        # been validated inside the round loop.
        recv, metadata, recv_counts, regroup_out, bwmm_counts = permute_a2av.func(
            rows,
            self.indices_2d.reshape((self.N,)),
            self.send_counts,
            self.recv_capacity,
            self.replica_group,
            given_regroup_indices=regroup if reuse else None,
            name_prefix=f"{self.name_prefix}{tag}_",
            read_ready_gate=True,
        )
        keep = self.NLE > 1 and not reuse
        _keep_live(metadata, recv_counts, bwmm_counts, *(() if keep else (regroup_out,)))
        return recv, regroup_out if keep else None

    def combine(self, rows, regroup_indices, tag):
        """``unpermute_a2av`` of expert-major ``rows`` back to the routed-row order."""
        return unpermute_a2av.func(
            rows,
            self.indices_2d.reshape((self.N,)),
            self.send_rank,
            self.recv_rank,
            self.replica_group,
            regroup_indices=regroup_indices,
            num_local_experts=self.NLE,
            name_prefix=f"{self.name_prefix}{tag}_",
        )

    def write_round_rows(self, dst, result, send_len_reg):
        """``dst[r] = result[r]`` for the rows ``r`` of this round only."""
        _indexed_row_copy(dst, result, self.combine_rows, send_len_reg, self.cols, self.col_offset)


@nki.jit
def a2av_moe_chunked_fwd(
    routed_input: nl.NkiTensor,
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    num_rounds: nl.NkiTensor,
    round_send_counts: nl.NkiTensor,
    round_source_indices: nl.NkiTensor,
    round_send_lengths: nl.NkiTensor,
    round_send_rank_counts: nl.NkiTensor,
    round_recv_rank_counts: nl.NkiTensor,
    round_combine_rows: nl.NkiTensor,
    round_block_expert: nl.NkiTensor,
    round_block_row_start: nl.NkiTensor,
    round_block_valid_rows: nl.NkiTensor,
    round_active_blocks: nl.NkiTensor,
    replica_group: ReplicaGroup,
    recv_capacity: int,
    block_size: int = 512,
    output_out: nl.NkiTensor = None,
    *,
    activation_function: ActFnType = ActFnType.SiLU,
    gate_and_up_proj_bias: nl.NkiTensor = None,
    down_proj_bias: nl.NkiTensor = None,
    gate_clamp_upper_limit: float = None,
    gate_clamp_lower_limit: float = None,
    up_clamp_lower_limit: float = None,
    up_clamp_upper_limit: float = None,
    name_prefix: str = "",
) -> nl.NkiTensor:
    """Chunked MoE forward: dispatch, packed multi-expert BWMM and combine, in R rounds.

    Summary:
        Runs ``nl.fori_loop(0, R)`` on Trn3 LNC=2. Round r dispatches the S_r rows the routing
        tables assign to it with ``permute_a2av``, runs ``blockwise_mm_shard_on_I_packed`` once
        over every local expert's received rows with the round's block tables, combines with
        ``unpermute_a2av`` and writes those S_r rows of the output. Every routed row belongs to
        exactly one round, so after R rounds every row is written once. Memory scales with the
        per-round capacity C_r, not with R or R_max.

    Dimensions:
        N: Routed rows on this rank (a multiple of 128).
        H: Hidden size.
        I: Expert intermediate size.
        EP: Expert-parallel ranks.
        NLE: Local experts per rank.
        R_max: Depth of the round tables; R <= R_max rounds run.
        NB: Block-table length, ceil(C_r / block_size) + NLE.

    Args:
        routed_input (nl.NkiTensor): [N, H] bf16 routed rows, destination-major per round
            through ``round_source_indices``.
        gate_up_proj_weight (nl.NkiTensor): [NLE, H, 2, I] gate and up weights of the local
            experts (packed BWMM layout).
        down_proj_weight (nl.NkiTensor): [NLE, I, H] down weights of the local experts.
        num_rounds (nl.NkiTensor): [1, 1] int32 R, the number of rounds to run, 1 <= R <= R_max.
            Must be identical on every rank of the replica group.
        round_send_counts (nl.NkiTensor): [R_max, EP, NLE] int32 rows this rank sends to each
            (destination, local expert) in each round.
        round_source_indices (nl.NkiTensor): [R_max, N] int32. Row r is a permutation of [0, N):
            the S_r rows of round r first, destination-major and grouped by local expert as in
            ``round_send_counts[r]``, then every other row in any order.
        round_send_lengths (nl.NkiTensor): [R_max] int32 S_r = ``round_send_counts[r].sum()``.
        round_send_rank_counts (nl.NkiTensor): [R_max, 1, EP] int32 ``round_send_counts`` summed
            over the local experts.
        round_recv_rank_counts (nl.NkiTensor): [R_max, 1, EP] int32 rows this rank receives from
            each source in each round (the sources' ``round_send_rank_counts`` for this rank).
        round_combine_rows (nl.NkiTensor): [R_max, N] int32 ``round_source_indices[r, :S_r]``,
            then N (skipped). Selects the output rows a round writes.
        round_block_expert (nl.NkiTensor): [R_max, NB, 1] int32, local expert of each block of
            round r (see the block tables note).
        round_block_row_start (nl.NkiTensor): [R_max, NB, 1] int32, first receive-buffer row of
            each block of round r.
        round_block_valid_rows (nl.NkiTensor): [R_max, NB, 1] int32, valid rows of each block of
            round r.
        round_active_blocks (nl.NkiTensor): [R_max, 1, 1] int32, active blocks of round r.
        replica_group (ReplicaGroup): EP replica group, at least 8 ranks in complete four-rank
            Trn3 device groups.
        recv_capacity (int): C_r, per-round receive rows, a multiple of ``block_size``. Every
            round must receive at most ``C_r - block_size + 1`` rows on every rank: a block reads
            and writes ``block_size`` rows from its first row. ``NLE * c_e + block_size`` fits
            any round of quota ``c_e``.
        block_size (int): BWMM block size B (256, 512 or 1024).
        output_out (nl.NkiTensor): Optional caller-owned [N, H] output. Caller-owned outputs
            are recommended: kernel-allocated outputs have been miscompiled under activation
            checkpointing.
        activation_function (ActFnType): Expert activation, SiLU (default) or Swish
            (``g * sigmoid(1.702 g)``).
        gate_and_up_proj_bias (nl.NkiTensor): Optional [NLE, 2, I] gate and up biases, in the
            compute dtype. Requires ``down_proj_bias``.
        down_proj_bias (nl.NkiTensor): Optional [NLE, H] down bias. Requires
            ``gate_and_up_proj_bias``.
        gate_clamp_upper_limit, gate_clamp_lower_limit (float): Optional clamp of the gate
            projection (after its bias) before the activation.
        up_clamp_lower_limit, up_clamp_upper_limit (float): Optional clamp of the up projection
            (after its bias).
        name_prefix (str): Prefix for every internal name, so one trace can call the kernel more
            than once. The default keeps the unprefixed names.

    Returns:
        output (nl.NkiTensor): [N, H] expert output in the routed-row order, before the routing
            scores. Row t is ``(act(clamp(x_t Wg + bg)) * clamp(x_t Wu + bu)) Wd + bd`` for the
            expert of row t; with the defaults, ``(silu(x_t Wg) * (x_t Wu)) Wd``.

    Notes:
        - Requires ``NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1`` in the runtime environment.
        - With R == 1 and C_r large enough for the dropless receive, the result is bitwise equal
          to the unchunked dispatch -> BWMM -> combine path.
        - No activation checkpoints are kept; ``a2av_moe_chunked_bwd`` recomputes them.
        - Block tables: the receive buffer is local-expert-major (expert e's rows follow expert
          e - 1's). With n_{r,e} the rows expert e receives in round r, expert e runs
          ceil(n_{r,e} / B) consecutive blocks; block k of e starts at row
          ``start_{r,e} + k * B`` (``start_{r,e}`` = rows of the earlier experts) with
          ``min(B, n_{r,e} - k * B)`` valid rows, and entries past the active blocks are expert
          0, row 0 and 0 valid rows. NB = ceil(C_r / B) + NLE. ``round_X[r]`` equals
          ``packed_block_tables(n_r, NB, B)`` (``a2av_moe_chunked_tables``).

    Pseudocode:
        out = output_out or new [N, H]
        for r in fori_loop(0, R):
            load the round-r rows of every table
            recv, _, _, regroup, _ = permute_a2av(x, idx_r, send_counts_r, C_r)  # _: kept live
            y = blockwise_mm_shard_on_I_packed(recv, no affinities, W, block tables of round r)
            res = unpermute_a2av(y, idx_r, send_rank_r, recv_rank_r, regroup)
            out[combine_rows_r] = res[combine_rows_r]
        return out
    """
    plan = _ChunkedPlan(
        routed_input,
        gate_up_proj_weight,
        down_proj_weight,
        num_rounds,
        round_send_counts,
        round_source_indices,
        round_send_lengths,
        round_send_rank_counts,
        round_recv_rank_counts,
        round_combine_rows,
        round_block_expert,
        round_block_row_start,
        round_block_valid_rows,
        round_active_blocks,
        recv_capacity,
        block_size,
        replica_group,
        name_prefix,
    )
    N, H, p = plan.N, plan.H, name_prefix
    expert_kwargs, clamp_limits = _expert_math(
        activation_function,
        gate_and_up_proj_bias,
        down_proj_bias,
        gate_clamp_upper_limit,
        gate_clamp_lower_limit,
        up_clamp_lower_limit,
        up_clamp_upper_limit,
    )
    if output_out is None:
        output_out = nl.ndarray((N, H), dtype=routed_input.dtype, buffer=nl.shared_hbm, name=f"{p}chunked_output")
    kernel_assert(tuple(output_out.shape) == (N, H), f"output_out must be {(N, H)}")
    rounds_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rounds_sb, src=num_rounds)
    rounds_reg = nisa.register_alloc()
    nisa.register_load(rounds_reg, rounds_sb)

    def round_body(i):
        send_len_reg = plan.load_round(i)
        recv, regroup = plan.dispatch(routed_input, "x")
        expert_out = nl.ndarray(
            (plan.recv_capacity, H), dtype=routed_input.dtype, buffer=nl.shared_hbm, name=f"{p}chunked_y"
        )
        blockwise_mm_shard_on_I_packed.func(
            recv,
            None,
            gate_up_proj_weight,
            down_proj_weight,
            block_size=block_size,
            skip_gate_proj=False,
            compute_dtype=nl.bfloat16,
            accumulation_dtype=nl.float32,
            checkpoint_activation=False,
            output_out=expert_out,
            **expert_kwargs,
            **plan.block_tables(),
        )
        nisa.core_barrier(expert_out, _LNC2_CORE_IDS)
        result = plan.combine(expert_out, regroup, "y")
        plan.write_round_rows(output_out, result, send_len_reg)

    nl.fori_loop(0, rounds_reg, round_body)
    return output_out


@nki.jit
def a2av_moe_chunked_bwd(
    routed_input: nl.NkiTensor,
    grad_combined: nl.NkiTensor,
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    num_rounds: nl.NkiTensor,
    round_send_counts: nl.NkiTensor,
    round_source_indices: nl.NkiTensor,
    round_send_lengths: nl.NkiTensor,
    round_send_rank_counts: nl.NkiTensor,
    round_recv_rank_counts: nl.NkiTensor,
    round_combine_rows: nl.NkiTensor,
    round_block_expert: nl.NkiTensor,
    round_block_row_start: nl.NkiTensor,
    round_block_valid_rows: nl.NkiTensor,
    round_active_blocks: nl.NkiTensor,
    replica_group: ReplicaGroup,
    recv_capacity: int,
    block_size: int = 512,
    grad_routed_out: nl.NkiTensor = None,
    gate_up_proj_weight_grad_out: nl.NkiTensor = None,
    down_proj_weight_grad_out: nl.NkiTensor = None,
    output_out: nl.NkiTensor = None,
    *,
    activation_function: ActFnType = ActFnType.SiLU,
    gate_and_up_proj_bias: nl.NkiTensor = None,
    down_proj_bias: nl.NkiTensor = None,
    gate_clamp_upper_limit: float = None,
    gate_clamp_lower_limit: float = None,
    up_clamp_lower_limit: float = None,
    up_clamp_upper_limit: float = None,
    bias_grad: bool = False,
    gate_and_up_proj_bias_grad_out: nl.NkiTensor = None,
    down_proj_bias_grad_out: nl.NkiTensor = None,
    name_prefix: str = "",
) -> tuple:
    """Chunked MoE backward: the gradients of ``a2av_moe_chunked_fwd``, in R rounds.

    Summary:
        Runs ``nl.fori_loop(0, R)`` on Trn3 LNC=2 with the forward's routing tables. Round r
        dispatches the routed input and the output gradient with the same counts (the second
        dispatch reuses the first one's regroup indices), recomputes the forward of every local
        expert with checkpoints, runs ``blockwise_mm_bwd_packed`` once over the round's blocks,
        adds the weight gradients into fp32 accumulators, combines the row gradients and writes
        the S_r rows of ``grad_routed``. It also combines the recomputed expert output and writes
        the S_r rows of ``output``, the forward output, so that a caller that applies routing
        scores outside the kernel can compute their gradient without keeping the forward output.

    Dimensions:
        N, H, I, EP, NLE, R_max, NB: As in ``a2av_moe_chunked_fwd``.

    Args:
        routed_input (nl.NkiTensor): [N, H] bf16 routed rows, destination-major per round
            through ``round_source_indices``.
        grad_combined (nl.NkiTensor): [N, H] gradient of the forward output, routed-row order.
        gate_up_proj_weight (nl.NkiTensor): [NLE, H, 2, I] gate and up weights of the local
            experts (packed BWMM layout).
        down_proj_weight (nl.NkiTensor): [NLE, I, H] down weights of the local experts.
        num_rounds (nl.NkiTensor): [1, 1] int32 R, the number of rounds to run, 1 <= R <= R_max.
            Must be identical on every rank of the replica group.
        round_send_counts, round_source_indices, round_send_lengths, round_send_rank_counts,
        round_recv_rank_counts: As in ``a2av_moe_chunked_fwd``.
        round_combine_rows (nl.NkiTensor): [R_max, N] int32 ``round_source_indices[r, :S_r]``,
            then N (skipped). Selects the output rows a round writes.
        round_block_expert (nl.NkiTensor): [R_max, NB, 1] int32, local expert of each block of
            round r (see the block tables note).
        round_block_row_start (nl.NkiTensor): [R_max, NB, 1] int32, first receive-buffer row of
            each block of round r.
        round_block_valid_rows (nl.NkiTensor): [R_max, NB, 1] int32, valid rows of each block of
            round r.
        round_active_blocks (nl.NkiTensor): [R_max, 1, 1] int32, active blocks of round r.
        replica_group (ReplicaGroup): EP replica group, at least 8 ranks in complete four-rank
            Trn3 device groups.
        recv_capacity (int): C_r, per-round receive rows, a multiple of ``block_size``. Every
            round must receive at most ``C_r - block_size + 1`` rows on every rank: a block reads
            and writes ``block_size`` rows from its first row. ``NLE * c_e + block_size`` fits
            any round of quota ``c_e``.
        block_size (int): BWMM block size B (256, 512 or 1024).
        grad_routed_out (nl.NkiTensor): Optional caller-owned [N, H] row gradient.
        gate_up_proj_weight_grad_out (nl.NkiTensor): Optional caller-owned [NLE, H, 2, I] fp32.
        down_proj_weight_grad_out (nl.NkiTensor): Optional caller-owned [NLE, I, H] fp32.
        output_out (nl.NkiTensor): Optional caller-owned [N, H] recomputed forward output.
        activation_function, gate_and_up_proj_bias, down_proj_bias, gate_clamp_upper_limit,
        gate_clamp_lower_limit, up_clamp_lower_limit, up_clamp_upper_limit: The forward's expert
            math, as in ``a2av_moe_chunked_fwd``.
        bias_grad (bool): Also return the fp32 gradients of the gate/up and down biases.
            Requires the biases.
        gate_and_up_proj_bias_grad_out (nl.NkiTensor): Optional caller-owned [NLE, 2, I] fp32.
        down_proj_bias_grad_out (nl.NkiTensor): Optional caller-owned [NLE, H] fp32.
        name_prefix (str): Prefix for every internal name, so one trace can call the kernel more
            than once. The default keeps the unprefixed names.

    Returns:
        grad_routed (nl.NkiTensor): [N, H] gradient of ``routed_input`` (its dtype).
        gate_up_proj_weight_grad (nl.NkiTensor): [NLE, H, 2, I] fp32.
        down_proj_weight_grad (nl.NkiTensor): [NLE, I, H] fp32.
        output (nl.NkiTensor): [N, H] the forward output, recomputed (routed_input's dtype).
            Rows that no round sends are left unwritten.
        gate_and_up_proj_bias_grad, down_proj_bias_grad (nl.NkiTensor): With ``bias_grad``,
            [NLE, 2, I] and [NLE, H] fp32, summed over the rounds like the weight gradients.

    Notes:
        - Requires ``NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1`` in the runtime environment.
        - The weight gradients are fp32 sums of per-round partials: ``blockwise_mm_bwd_packed``
          accumulates a round's blocks in fp32 and returns that round's per-expert weight
          gradient in fp32, and the kernel adds those partials into fp32 accumulators, which it
          zeroes first. Nothing is rounded to the weight dtype; the caller casts. With R == 1
          they equal the fp32 accumulators of the unchunked gradient exactly; with R > 1 the
          fp32 sum is grouped by round.
        - The row gradient is bitwise equal to the unchunked path for any R: each row's gradient
          depends only on that row.
        - ``output`` is bitwise equal to ``a2av_moe_chunked_fwd``'s output for the same inputs and
          tables: it is the same BWMM forward, here with checkpoints, through the same combine.
        - A local expert with no rows in a round gets a zero partial (``blockwise_mm_bwd_packed``
          zeroes it), so an expert with no rows at all gets an exactly zero weight gradient.
        - Block tables: the receive buffer is local-expert-major (expert e's rows follow expert
          e - 1's). With n_{r,e} the rows expert e receives in round r, expert e runs
          ceil(n_{r,e} / B) consecutive blocks; block k of e starts at row
          ``start_{r,e} + k * B`` (``start_{r,e}`` = rows of the earlier experts) with
          ``min(B, n_{r,e} - k * B)`` valid rows, and entries past the active blocks are expert
          0, row 0 and 0 valid rows. NB = ceil(C_r / B) + NLE. ``round_X[r]`` equals
          ``packed_block_tables(n_r, NB, B)`` (``a2av_moe_chunked_tables``).
        - No HBM output is left write-only; see the module docstring.

    Pseudocode:
        dW = zeros (fp32); db = zeros (fp32) with bias_grad
        for r in fori_loop(0, R):
            load the round-r rows of every table
            X, _, _, regroup, _ = permute_a2av(x, idx_r, send_counts_r, C_r)  # _: kept live
            dY = permute_a2av(dy, idx_r, send_counts_r, C_r, given_regroup_indices=regroup)
            Y, ckpt = blockwise_mm_shard_on_I_packed(X, checkpoint_activation=True, block tables)
            res = unpermute_a2av(Y, idx_r, send_rank_r, recv_rank_r, regroup)
            output[combine_rows_r] = res[combine_rows_r]
            dX, dWgu_r, dWd_r[, db_r] = blockwise_mm_bwd_packed(X, ckpt, dY, block tables)
            dW += (dWgu_r, dWd_r)
            db += db_r  # with bias_grad
            res = unpermute_a2av(dX, idx_r, send_rank_r, recv_rank_r, regroup)
            grad_routed[combine_rows_r] = res[combine_rows_r]
        return grad_routed, dW, output[, db]
    """
    plan = _ChunkedPlan(
        routed_input,
        gate_up_proj_weight,
        down_proj_weight,
        num_rounds,
        round_send_counts,
        round_source_indices,
        round_send_lengths,
        round_send_rank_counts,
        round_recv_rank_counts,
        round_combine_rows,
        round_block_expert,
        round_block_row_start,
        round_block_valid_rows,
        round_active_blocks,
        recv_capacity,
        block_size,
        replica_group,
        name_prefix,
    )
    N, H, NLE, I_TP, p = plan.N, plan.H, plan.NLE, plan.I_TP, name_prefix
    expert_kwargs, clamp_limits = _expert_math(
        activation_function,
        gate_and_up_proj_bias,
        down_proj_bias,
        gate_clamp_upper_limit,
        gate_clamp_lower_limit,
        up_clamp_lower_limit,
        up_clamp_upper_limit,
    )
    kernel_assert(not bias_grad or gate_and_up_proj_bias is not None, "bias_grad requires the biases")
    kernel_assert(
        bias_grad or (gate_and_up_proj_bias_grad_out is None and down_proj_bias_grad_out is None),
        "Bias gradient outputs require bias_grad=True",
    )
    kernel_assert(tuple(grad_combined.shape) == (N, H), f"grad_combined must be {(N, H)}")
    if grad_routed_out is None:
        grad_routed_out = nl.ndarray(
            (N, H), dtype=routed_input.dtype, buffer=nl.shared_hbm, name=f"{p}chunked_grad_routed"
        )
    if gate_up_proj_weight_grad_out is None:
        gate_up_proj_weight_grad_out = nl.ndarray(
            (NLE, H, 2, I_TP), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{p}chunked_gate_up_grad"
        )
    if down_proj_weight_grad_out is None:
        down_proj_weight_grad_out = nl.ndarray(
            (NLE, I_TP, H), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{p}chunked_down_grad"
        )
    if output_out is None:
        output_out = nl.ndarray((N, H), dtype=routed_input.dtype, buffer=nl.shared_hbm, name=f"{p}chunked_output")
    kernel_assert(tuple(output_out.shape) == (N, H), f"output_out must be {(N, H)}")
    kernel_assert(
        tuple(gate_up_proj_weight_grad_out.shape) == (NLE, H, 2, I_TP)
        and tuple(down_proj_weight_grad_out.shape) == (NLE, I_TP, H)
        and gate_up_proj_weight_grad_out.dtype == nl.float32
        and down_proj_weight_grad_out.dtype == nl.float32,
        "weight-gradient outputs must be fp32 [NLE, H, 2, I] and [NLE, I, H]",
    )
    gate_up_acc = gate_up_proj_weight_grad_out.reshape((NLE * H, 2 * I_TP))
    down_acc = down_proj_weight_grad_out.reshape((NLE * I_TP, H))
    _fill_rows(gate_up_acc, 0.0, plan.program_id, plan.num_programs)
    _fill_rows(down_acc, 0.0, plan.program_id, plan.num_programs)
    if bias_grad:
        if gate_and_up_proj_bias_grad_out is None:
            gate_and_up_proj_bias_grad_out = nl.ndarray(
                (NLE, 2, I_TP), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{p}chunked_gate_up_bias_grad"
            )
        if down_proj_bias_grad_out is None:
            down_proj_bias_grad_out = nl.ndarray(
                (NLE, H), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{p}chunked_down_bias_grad"
            )
        kernel_assert(
            tuple(gate_and_up_proj_bias_grad_out.shape) == (NLE, 2, I_TP)
            and tuple(down_proj_bias_grad_out.shape) == (NLE, H)
            and gate_and_up_proj_bias_grad_out.dtype == nl.float32
            and down_proj_bias_grad_out.dtype == nl.float32,
            "bias-gradient outputs must be fp32 [NLE, 2, I] and [NLE, H]",
        )
        gate_up_bias_acc = gate_and_up_proj_bias_grad_out.reshape((NLE, 2 * I_TP))
        down_bias_acc = down_proj_bias_grad_out
        _fill_rows(gate_up_bias_acc, 0.0, plan.program_id, plan.num_programs)
        _fill_rows(down_bias_acc, 0.0, plan.program_id, plan.num_programs)
    rounds_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rounds_sb, src=num_rounds)
    rounds_reg = nisa.register_alloc()
    nisa.register_load(rounds_reg, rounds_sb)
    B = block_size

    def round_body(i):
        send_len_reg = plan.load_round(i)
        x_recv, regroup = plan.dispatch(routed_input, "x")
        dy_recv, _ = plan.dispatch(grad_combined, "dy", regroup=regroup)
        expert_out = nl.ndarray(
            (plan.recv_capacity, H), dtype=routed_input.dtype, buffer=nl.shared_hbm, name=f"{p}chunked_y"
        )
        dx_recv = nl.ndarray(
            (plan.recv_capacity, H), dtype=routed_input.dtype, buffer=nl.shared_hbm, name=f"{p}chunked_dx"
        )
        gate_up_ckpt = nl.ndarray(
            (plan.num_blocks, 2, I_TP, B),
            dtype=gate_up_proj_weight.dtype,
            buffer=nl.shared_hbm,
            name=f"{p}chunked_gu_ckpt",
        )
        # fp32, so blockwise_mm_bwd_packed returns its fp32 accumulator without rounding it.
        gate_up_grad = nl.ndarray(
            (NLE, H, 2, I_TP), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{p}chunked_gu_round_fp32"
        )
        down_grad = nl.ndarray((NLE, I_TP, H), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{p}chunked_dn_round_fp32")
        bias_grad_kwargs = {}
        if bias_grad:
            # Per-round partials; blockwise_mm_bwd_packed zeroes an expert with no blocks.
            gate_up_bias_grad = nl.ndarray(
                (NLE, 2, I_TP), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{p}chunked_gu_bias_round_fp32"
            )
            down_bias_grad = nl.ndarray(
                (NLE, H), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{p}chunked_dn_bias_round_fp32"
            )
            bias_grad_kwargs = {
                "bias_grad": True,
                "gate_and_up_proj_bias_grad_out": gate_up_bias_grad,
                "down_proj_bias_grad_out": down_bias_grad,
            }
        blockwise_mm_shard_on_I_packed.func(
            x_recv,
            None,
            gate_up_proj_weight,
            down_proj_weight,
            block_size=B,
            skip_gate_proj=False,
            compute_dtype=nl.bfloat16,
            accumulation_dtype=nl.float32,
            checkpoint_activation=True,
            output_out=expert_out,
            gate_up_activations_T_out=gate_up_ckpt,
            **expert_kwargs,
            **plan.block_tables(),
        )
        nisa.core_barrier(expert_out, _LNC2_CORE_IDS)
        plan.write_round_rows(output_out, plan.combine(expert_out, regroup, "y"), send_len_reg)
        blockwise_mm_bwd_packed.func(
            x_recv,
            None,
            gate_up_proj_weight,
            down_proj_weight,
            gate_up_ckpt,
            None,
            dy_recv,
            block_size=B,
            activation_type=activation_function,
            skip_gate_proj=False,
            compute_dtype=nl.bfloat16,
            accumulation_dtype=nl.float32,
            clamp_limits=clamp_limits,
            hidden_states_grad_out=dx_recv,
            gate_up_proj_weight_grad_out=gate_up_grad,
            down_proj_weight_grad_out=down_grad,
            name_prefix=f"{p}bwd_",
            **bias_grad_kwargs,
            **plan.block_tables(),
        )
        nisa.core_barrier(dx_recv, _LNC2_CORE_IDS)
        _accumulate_fp32(gate_up_acc, 0, gate_up_grad.reshape((NLE * H, 2 * I_TP)), plan.program_id, plan.num_programs)
        _accumulate_fp32(down_acc, 0, down_grad.reshape((NLE * I_TP, H)), plan.program_id, plan.num_programs)
        if bias_grad:
            _accumulate_fp32(
                gate_up_bias_acc, 0, gate_up_bias_grad.reshape((NLE, 2 * I_TP)), plan.program_id, plan.num_programs
            )
            _accumulate_fp32(down_bias_acc, 0, down_bias_grad, plan.program_id, plan.num_programs)
        result = plan.combine(dx_recv, regroup, "dx")
        plan.write_round_rows(grad_routed_out, result, send_len_reg)

    nl.fori_loop(0, rounds_reg, round_body)
    if bias_grad:
        return (
            grad_routed_out,
            gate_up_proj_weight_grad_out,
            down_proj_weight_grad_out,
            output_out,
            gate_and_up_proj_bias_grad_out,
            down_proj_bias_grad_out,
        )
    return grad_routed_out, gate_up_proj_weight_grad_out, down_proj_weight_grad_out, output_out
