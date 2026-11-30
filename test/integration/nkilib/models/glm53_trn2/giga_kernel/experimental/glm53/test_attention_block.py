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

"""Trn2/LNC2 correctness and exact-shape compile tests for GLM5.3 DSA attention."""

import inspect

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.kv_row_layout import ROW_BYTES
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_bias import append_spec_rows_sbuf
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_cache_write import (
    update_kv_cache,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_constants import (
    P_MAX,
    MlaDecodeShape,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.attention_block import (
    _INPUT_PUBLICATION_RELAY_PIPE_ID,
    assemble_full_input,
    glm53_dsa_attention_decode_layer_trn2_kernel,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.attention_block_torch import (
    glm53_dsa_attention_decode_layer_trn2_torch_ref,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.test_attention_block_lnc2_utils import (
    build_exact_production_compile_inputs,
    build_small_trn2_inputs,
)
from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.test_attention_block_utils import (
    DsaAttentionLayerConfig,
    make_dsa_attention_layer_comparator,
)
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import (
    CollectiveUnitTestFramework,
    SimDistRunner,
)
from test.utils.unit_test_framework import UnitTestFramework

_NON_TRN2 = list(set(Platforms) - {Platforms.TRN2})
_LNC_CORES = (0, 1)
"""These probes exercise the LNC2 SBUF relay specifically, so the launch width is fixed."""

_RELAY_PROBE_ROWS = 2
_RELAY_PROBE_COLUMNS = 6144
_RELAY_PROBE_SECOND_PIPE_ID = 9
_CACHE_PROBE_BLOCK_SIZE = 32
_CACHE_PROBE_PAYLOAD = 0xA5
_CACHE_PROBE_NEXT_LAYER_VALUE = 0x5A
_CACHE_PROBE_SHAPE = MlaDecodeShape(
    num_seqs=1,
    spec=2,
    num_heads=1,
    kv_lora_dim=512,
    qk_rope_dim=128,
    num_prior=128,
    num_blocks=1,
    block_size=_CACHE_PROBE_BLOCK_SIZE,
    max_blocks=1,
    block_shift=5,
    cp_degree=1,
    cp_rank=0,
    dtype=nl.bfloat16,
)
_SBUF_SIBLING_MOVE_SHAPE = MlaDecodeShape(
    num_seqs=2,
    spec=8,
    num_heads=1,
    kv_lora_dim=512,
    qk_rope_dim=64,
    num_prior=2048,
    num_blocks=1,
    block_size=32,
    max_blocks=1,
    block_shift=5,
    cp_degree=1,
    cp_rank=0,
    dtype=nl.bfloat16,
)
_SBUF_SIBLING_MOVE_TOK = _SBUF_SIBLING_MOVE_SHAPE.spec
_BF16_NAN_PAYLOAD_WORDS = np.array(
    [0x7F81, 0x7FA5, 0x7FC1, 0x7FFF, 0xFF81, 0xFFA5, 0xFFC1, 0xFFFF],
    dtype="<u2",
)


def _stage_lane_owned_input(x_shard: nl.NkiTensor, name: str) -> nl.NkiTensor:
    """Recreate the shared-HBM ownership of a preceding composed layer."""
    rows, columns = x_shard.shape
    program_id = nl.program_id(0)
    columns_per_program = columns // len(_LNC_CORES)
    owned_start = program_id * columns_per_program
    owned_end = owned_start + columns_per_program
    staged = nl.ndarray(
        (rows, columns),
        dtype=x_shard.dtype,
        buffer=nl.shared_hbm,
        name=name,
    )
    owned_sb = nl.ndarray(
        (rows, columns_per_program),
        dtype=x_shard.dtype,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(dst=owned_sb, src=x_shard[0:rows, owned_start:owned_end])
    nisa.dma_copy(dst=staged[0:rows, owned_start:owned_end], src=owned_sb)
    nisa.core_barrier(data=staged, cores=_LNC_CORES)
    return staged


def _assemble_full_input_with_pipe(
    x_shard: nl.NkiTensor,
    rows: int,
    columns: int,
    pipe_id: int,
) -> nl.NkiTensor:
    """Test-only copy of the production relay with a selectable constant pipe."""
    program_id = nl.program_id(0)
    columns_per_program = columns // len(_LNC_CORES)
    owned_start = program_id * columns_per_program
    owned_end = owned_start + columns_per_program
    peer_program = 1 - program_id

    owned_input_sb = nl.ndarray(
        (rows, columns_per_program),
        dtype=x_shard.dtype,
        buffer=nl.sbuf,
    )
    peer_input_sb = nl.ndarray(
        (rows, columns_per_program),
        dtype=x_shard.dtype,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(
        dst=owned_input_sb,
        src=x_shard[0:rows, owned_start:owned_end],
    )
    nisa.sendrecv(
        src=owned_input_sb,
        dst=peer_input_sb,
        send_to_rank=peer_program,
        recv_from_rank=peer_program,
        pipe_id=pipe_id,
    )

    assembled_input_sb = nl.ndarray(
        (nl.tile_size.pmax, columns),
        dtype=x_shard.dtype,
        buffer=nl.sbuf,
    )
    if program_id == 0:
        nisa.tensor_copy(
            dst=assembled_input_sb[0:rows, 0:columns_per_program],
            src=owned_input_sb,
        )
        nisa.tensor_copy(
            dst=assembled_input_sb[0:rows, columns_per_program:columns],
            src=peer_input_sb,
        )
    return assembled_input_sb


def _publish_relay_probe_output(
    assembled: nl.NkiTensor,
    dtype,
    name: str,
) -> nl.NkiTensor:
    out = nl.ndarray(
        (_RELAY_PROBE_ROWS, _RELAY_PROBE_COLUMNS),
        dtype=dtype,
        buffer=nl.shared_hbm,
        name=name,
    )
    if nl.program_id(0) == 0:
        nisa.dma_copy(
            dst=out,
            src=assembled[
                0:_RELAY_PROBE_ROWS,
                0:_RELAY_PROBE_COLUMNS,
            ],
        )
    return out


@nki.jit
def _two_attention_relays_same_pipe_kernel(
    first_input: nl.NkiTensor,
    second_input: nl.NkiTensor,
):
    """Issue two production input relays on pipe 8 without an extra fence."""
    first_staged = _stage_lane_owned_input(first_input, "relay_probe_first_staged")
    second_staged = _stage_lane_owned_input(second_input, "relay_probe_second_staged")
    first_assembled = assemble_full_input(
        first_staged,
        _RELAY_PROBE_ROWS,
        _RELAY_PROBE_COLUMNS,
        nl.program_id(0),
    )
    first_out = _publish_relay_probe_output(
        first_assembled,
        first_input.dtype,
        "relay_probe_first_out",
    )
    second_assembled = assemble_full_input(
        second_staged,
        _RELAY_PROBE_ROWS,
        _RELAY_PROBE_COLUMNS,
        nl.program_id(0),
    )
    second_out = _publish_relay_probe_output(
        second_assembled,
        second_input.dtype,
        "relay_probe_second_out",
    )
    nisa.core_barrier(data=first_out, cores=_LNC_CORES)
    nisa.core_barrier(data=second_out, cores=_LNC_CORES)
    return first_out, second_out


@nki.jit
def _two_attention_relays_same_pipe_fenced_kernel(
    first_input: nl.NkiTensor,
    second_input: nl.NkiTensor,
):
    """Put a shared-HBM completion fence between two pipe-8 relays."""
    first_staged = _stage_lane_owned_input(first_input, "relay_fence_first_staged")
    second_staged = _stage_lane_owned_input(second_input, "relay_fence_second_staged")
    first_assembled = assemble_full_input(
        first_staged,
        _RELAY_PROBE_ROWS,
        _RELAY_PROBE_COLUMNS,
        nl.program_id(0),
    )
    first_out = _publish_relay_probe_output(
        first_assembled,
        first_input.dtype,
        "relay_fence_first_out",
    )
    nisa.core_barrier(data=first_out, cores=_LNC_CORES)
    second_assembled = assemble_full_input(
        second_staged,
        _RELAY_PROBE_ROWS,
        _RELAY_PROBE_COLUMNS,
        nl.program_id(0),
    )
    second_out = _publish_relay_probe_output(
        second_assembled,
        second_input.dtype,
        "relay_fence_second_out",
    )
    nisa.core_barrier(data=second_out, cores=_LNC_CORES)
    return first_out, second_out


@nki.jit
def _two_attention_relays_distinct_pipes_kernel(
    first_input: nl.NkiTensor,
    second_input: nl.NkiTensor,
):
    """Issue the same two relays on compile-time pipe IDs 8 and 9."""
    first_staged = _stage_lane_owned_input(first_input, "relay_distinct_first_staged")
    second_staged = _stage_lane_owned_input(second_input, "relay_distinct_second_staged")
    first_assembled = _assemble_full_input_with_pipe(
        first_staged,
        _RELAY_PROBE_ROWS,
        _RELAY_PROBE_COLUMNS,
        _INPUT_PUBLICATION_RELAY_PIPE_ID,
    )
    first_out = _publish_relay_probe_output(
        first_assembled,
        first_input.dtype,
        "relay_distinct_first_out",
    )
    second_assembled = _assemble_full_input_with_pipe(
        second_staged,
        _RELAY_PROBE_ROWS,
        _RELAY_PROBE_COLUMNS,
        _RELAY_PROBE_SECOND_PIPE_ID,
    )
    second_out = _publish_relay_probe_output(
        second_assembled,
        second_input.dtype,
        "relay_distinct_second_out",
    )
    nisa.core_barrier(data=first_out, cores=_LNC_CORES)
    nisa.core_barrier(data=second_out, cores=_LNC_CORES)
    return first_out, second_out


def _build_two_relay_probe_inputs(_config=None) -> dict[str, np.ndarray]:
    first = np.empty(
        (_RELAY_PROBE_ROWS, _RELAY_PROBE_COLUMNS),
        dtype=ml_dtypes.bfloat16,
    )
    second = np.empty_like(first)
    midpoint = _RELAY_PROBE_COLUMNS // 2
    first[0, :midpoint] = 11
    first[0, midpoint:] = 12
    first[1, :midpoint] = 13
    first[1, midpoint:] = 14
    second[0, :midpoint] = 101
    second[0, midpoint:] = 102
    second[1, :midpoint] = 103
    second[1, midpoint:] = 104
    return {"first_input": first, "second_input": second}


def _two_relay_probe_ref(
    first_input: np.ndarray,
    second_input: np.ndarray,
) -> dict[str, np.ndarray]:
    return {"output_0": first_input, "output_1": second_input}


def _two_relay_probe_outputs(
    kernel_input: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {
        "output_0": np.zeros_like(kernel_input["first_input"]),
        "output_1": np.zeros_like(kernel_input["second_input"]),
    }


@nki.jit
def _stacked_cache_negative_slot_probe(
    kv_cache: nl.NkiTensor,
    packed_new: nl.NkiTensor,
    new_slot_mapping: nl.NkiTensor,
):
    """Verify that layer-local skipped scatters cannot address the next layer."""
    packed_new_sb = nl.ndarray(
        (P_MAX, ROW_BYTES),
        dtype=nl.uint8,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(dst=packed_new_sb, src=packed_new)
    if nl.program_id(0) == 0:
        update_kv_cache(
            kv_cache=kv_cache[0],
            packed_new=packed_new_sb,
            new_slot_mapping=new_slot_mapping,
            mla=_CACHE_PROBE_SHAPE,
        )
    nisa.core_barrier(data=kv_cache, cores=_LNC_CORES)

    next_layer_row0 = nl.ndarray(
        (1, ROW_BYTES),
        dtype=nl.uint8,
        buffer=nl.shared_hbm,
        name="stacked_cache_next_layer_row0",
    )
    if nl.program_id(0) == 0:
        row_sb = nl.ndarray((1, ROW_BYTES), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=row_sb,
            src=kv_cache[1].reshape((_CACHE_PROBE_BLOCK_SIZE, ROW_BYTES))[0:1, 0:ROW_BYTES],
        )
        nisa.dma_copy(dst=next_layer_row0, src=row_sb)
    nisa.core_barrier(data=next_layer_row0, cores=_LNC_CORES)
    return next_layer_row0


def _build_stacked_cache_negative_slot_probe_inputs(
    _config=None,
) -> dict[str, np.ndarray]:
    kv_cache = np.zeros(
        (2, 1, 1, _CACHE_PROBE_BLOCK_SIZE, ROW_BYTES),
        dtype=np.uint8,
    )
    kv_cache[1, 0, 0, 0, :] = _CACHE_PROBE_NEXT_LAYER_VALUE
    packed_new = np.full(
        (P_MAX, ROW_BYTES),
        _CACHE_PROBE_PAYLOAD,
        dtype=np.uint8,
    )
    new_slot_mapping = np.full((1, _CACHE_PROBE_SHAPE.spec), -1, dtype=np.int32)
    return {
        "kv_cache": kv_cache,
        "packed_new": packed_new,
        "new_slot_mapping": new_slot_mapping,
    }


def _stacked_cache_negative_slot_probe_ref(
    kv_cache: np.ndarray,
    packed_new: np.ndarray,
    new_slot_mapping: np.ndarray,
) -> dict[str, np.ndarray]:
    del packed_new, new_slot_mapping
    return {
        "output_0": kv_cache[1].reshape((_CACHE_PROBE_BLOCK_SIZE, ROW_BYTES))[0:1].copy(),
    }


def _stacked_cache_negative_slot_probe_outputs(
    _kernel_input: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {
        "output_0": np.zeros((1, ROW_BYTES), dtype=np.uint8),
    }


@nki.jit
def _append_spec_rows_sbuf_byte_preservation_probe(
    packed_rows: nl.NkiTensor,
):
    """Expose the second sequence after the exact-mode uint8/BF16 two-transpose move."""
    output = nl.ndarray(
        (_SBUF_SIBLING_MOVE_SHAPE.spec, ROW_BYTES),
        dtype=nl.uint8,
        buffer=nl.shared_hbm,
        name="append_spec_rows_sbuf_byte_preservation",
    )
    if nl.program_id(0) == 0:
        packed_rows_sb = nl.ndarray(
            (P_MAX, ROW_BYTES),
            dtype=nl.uint8,
            buffer=nl.sbuf,
        )
        nisa.dma_copy(
            dst=packed_rows_sb[
                0 : _SBUF_SIBLING_MOVE_SHAPE.num_tokens,
                0:ROW_BYTES,
            ],
            src=packed_rows,
        )
        rows_u8 = nl.ndarray(
            (
                P_MAX,
                1,
                _SBUF_SIBLING_MOVE_SHAPE.num_key_tiles,
                ROW_BYTES,
            ),
            dtype=nl.uint8,
            buffer=nl.sbuf,
        )
        rows_bf = rows_u8.view(nl.bfloat16)
        append_spec_rows_sbuf(
            rows_bf=rows_bf,
            slot=0,
            packed_new=packed_rows_sb,
            tok=_SBUF_SIBLING_MOVE_TOK,
            mla=_SBUF_SIBLING_MOVE_SHAPE,
        )
        nisa.dma_copy(
            dst=output,
            src=rows_u8[
                0 : _SBUF_SIBLING_MOVE_SHAPE.spec,
                0,
                _SBUF_SIBLING_MOVE_SHAPE.num_prior_tiles,
                0:ROW_BYTES,
            ],
        )
    nisa.core_barrier(data=output, cores=_LNC_CORES)
    return output


def _build_append_spec_rows_sbuf_byte_preservation_inputs(
    _config=None,
) -> dict[str, np.ndarray]:
    """Build arbitrary packed bytes and inject distinct positive/negative BF16 NaNs."""
    rows = np.arange(
        _SBUF_SIBLING_MOVE_SHAPE.num_tokens * ROW_BYTES,
        dtype=np.uint32,
    ).reshape(_SBUF_SIBLING_MOVE_SHAPE.num_tokens, ROW_BYTES)
    row_ids = np.arange(
        _SBUF_SIBLING_MOVE_SHAPE.num_tokens,
        dtype=np.uint32,
    ).reshape(-1, 1)
    packed_rows = ((rows * 29 + row_ids * 73 + (rows // 2) * 11) & 0xFF).astype(np.uint8)

    nan_pairs = _BF16_NAN_PAYLOAD_WORDS.view(np.uint8).reshape(-1, 2)
    nan_offsets = (0, 2, 126, 128, 254, 256, 510, 512, ROW_BYTES - 2)
    for row in range(_SBUF_SIBLING_MOVE_SHAPE.num_tokens):
        for pair_index, byte_offset in enumerate(nan_offsets):
            packed_rows[row, byte_offset : byte_offset + 2] = nan_pairs[(row + pair_index) % len(nan_pairs)]
    return {"packed_rows": packed_rows}


def _append_spec_rows_sbuf_byte_preservation_ref(
    packed_rows: np.ndarray,
) -> dict[str, np.ndarray]:
    """The second sequence must survive the sibling move byte for byte."""
    start = _SBUF_SIBLING_MOVE_TOK
    end = start + _SBUF_SIBLING_MOVE_SHAPE.spec
    return {"output_0": packed_rows[start:end].copy()}


def _append_spec_rows_sbuf_byte_preservation_outputs(
    _kernel_input: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {
        "output_0": np.zeros(
            (_SBUF_SIBLING_MOVE_SHAPE.spec, ROW_BYTES),
            dtype=np.uint8,
        )
    }


def _to_kernel_abi(inputs: dict) -> dict:
    """Drop fixture keys the kernel does not declare, keeping the must-alias suffixes."""
    kernel_parameters = inspect.signature(glm53_dsa_attention_decode_layer_trn2_kernel).parameters
    return {
        name: value for name, value in inputs.items() if name.removesuffix(".must_alias_input") in kernel_parameters
    }


def test_append_spec_rows_sbuf_byte_preservation_pattern_is_discriminating() -> None:
    """Prove the byte golden contains payload-bearing BF16 NaNs across transpose tiles."""
    inputs = _build_append_spec_rows_sbuf_byte_preservation_inputs()
    packed_rows = inputs["packed_rows"]
    expected = _append_spec_rows_sbuf_byte_preservation_ref(**inputs)["output_0"]
    start = _SBUF_SIBLING_MOVE_TOK

    np.testing.assert_array_equal(
        expected,
        packed_rows[start : start + _SBUF_SIBLING_MOVE_SHAPE.spec],
    )
    expected_bf16 = expected.view(ml_dtypes.bfloat16).astype(np.float32)
    assert np.count_nonzero(np.isnan(expected_bf16)) >= (_SBUF_SIBLING_MOVE_SHAPE.spec * len(_BF16_NAN_PAYLOAD_WORDS))
    nan_words = expected.view("<u2")[np.isnan(expected_bf16)]
    assert set(_BF16_NAN_PAYLOAD_WORDS.tolist()).issubset(set(nan_words.tolist()))


@pytest.mark.platforms(exclude=_NON_TRN2)
class TestGlm53DsaAttentionDecodeLayerTrn2:
    """Component correctness plus the frozen 128-rank production compilation."""

    @pytest.mark.fast
    @pytest.mark.skip_simulation
    @pytest.mark.parametrize(
        "kernel_entry",
        [
            pytest.param(
                _two_attention_relays_same_pipe_kernel,
                id="same-pipe",
            ),
            pytest.param(
                _two_attention_relays_same_pipe_fenced_kernel,
                id="same-pipe-fenced",
            ),
            pytest.param(
                _two_attention_relays_distinct_pipes_kernel,
                id="distinct-pipes",
            ),
        ],
    )
    def test_two_unrolled_attention_input_relays_are_bit_exact_at_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        kernel_entry,
    ):
        """Discriminate pipe reuse, an ordering fence, and per-call pipe IDs."""
        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_entry,
            torch_ref=_two_relay_probe_ref,
            kernel_input_generator=_build_two_relay_probe_inputs,
            output_tensor_descriptor=_two_relay_probe_outputs,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            rtol=0.0,
            atol=0.0,
        )

    @pytest.mark.fast
    @pytest.mark.skip_simulation
    def test_negative_cache_slots_do_not_touch_next_stacked_layer_at_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        """Keep layer-1 row zero intact when layer 0 scatters only skipped rows."""
        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_stacked_cache_negative_slot_probe,
            torch_ref=_stacked_cache_negative_slot_probe_ref,
            kernel_input_generator=_build_stacked_cache_negative_slot_probe_inputs,
            output_tensor_descriptor=_stacked_cache_negative_slot_probe_outputs,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            rtol=0.0,
            atol=0.0,
        )

    @pytest.mark.fast
    @pytest.mark.skip_simulation
    def test_exact_sbuf_sibling_move_preserves_packed_bytes_at_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        """Reject BF16 canonicalization anywhere in the exact sibling-row move."""
        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_append_spec_rows_sbuf_byte_preservation_probe,
            torch_ref=_append_spec_rows_sbuf_byte_preservation_ref,
            kernel_input_generator=_build_append_spec_rows_sbuf_byte_preservation_inputs,
            output_tensor_descriptor=_append_spec_rows_sbuf_byte_preservation_outputs,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            rtol=0.0,
            atol=0.0,
        )

    @pytest.mark.high_rank
    def test_exact_cp4_token16_block_sharded_oproj_matches_torch_at_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Exercise one production DP replica's CP4×token16 o_proj ownership."""
        cfg = DsaAttentionLayerConfig(
            ranks=64,
            dp_size=1,
            cp_degree=4,
            head_shard=1,
            oproj_tp=16,
            context=1024,
            index_topk=128,
        )
        # The layer issues more collectives than the simulator replays by default.
        monkeypatch.setattr(SimDistRunner, "MAX_COLLECTIVE_PASSES", 24)
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_dsa_attention_decode_layer_trn2_kernel,
            torch_ref=glm53_dsa_attention_decode_layer_trn2_torch_ref,
            per_rank_input_generator=lambda rank_id: build_small_trn2_inputs(
                cfg,
                rank_id,
            ),
            collective_ranks=cfg.ranks,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=[
                "attn_out",
                "gather_indices_out",
                "positions_km_out",
                "kv_cache",
                "idx_k_cache",
            ],
            custom_comparator=make_dsa_attention_layer_comparator(cfg),
            rtol=3e-2,
            atol=1e-2,
        )

    @pytest.mark.fast
    @pytest.mark.high_rank
    def test_exact_cp8_token8_block_sharded_oproj_matches_torch_at_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """One node of the CP8 point: eight sequences of CP8 x token8, one row per rank, o_proj TP16."""
        cfg = DsaAttentionLayerConfig(
            ranks=64,
            dp_size=1,
            cp_degree=8,
            head_shard=1,
            t_shard=1,
            oproj_tp=16,
            context=1024,
            index_topk=128,
        )
        # The layer issues more collectives than the simulator replays by default.
        monkeypatch.setattr(SimDistRunner, "MAX_COLLECTIVE_PASSES", 24)
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_dsa_attention_decode_layer_trn2_kernel,
            torch_ref=glm53_dsa_attention_decode_layer_trn2_torch_ref,
            per_rank_input_generator=lambda rank_id: build_small_trn2_inputs(
                cfg,
                rank_id,
            ),
            collective_ranks=cfg.ranks,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=[
                "attn_out",
                "gather_indices_out",
                "positions_km_out",
                "kv_cache",
                "idx_k_cache",
            ],
            custom_comparator=make_dsa_attention_layer_comparator(cfg),
            rtol=3e-2,
            atol=1e-2,
        )

    @pytest.mark.compile_only
    def test_exact_128_rank_dp2_cp4_token16_tp16_compiles_lnc2(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ):
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=glm53_dsa_attention_decode_layer_trn2_kernel,
            torch_ref=glm53_dsa_attention_decode_layer_trn2_torch_ref,
            per_rank_input_generator=build_exact_production_compile_inputs,
            collective_ranks=128,
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            output_keys=[
                "attn_out",
                "gather_indices_out",
                "positions_km_out",
                "kv_cache",
                "idx_k_cache",
            ],
            profile_only=True,
        )
