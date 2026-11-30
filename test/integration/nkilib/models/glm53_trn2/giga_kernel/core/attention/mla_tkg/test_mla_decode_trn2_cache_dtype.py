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

"""Packed latent-cache format tests for GLM5.3 MLA decode on Trn2: Trn2's float8_e4m3, max 240."""

import ml_dtypes
import numpy as np
import pytest
import torch
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.kv_row_layout import (
    LATENT_BYTES,
    LATENT_MAX,
    ROPE_BYTES,
    ROW_BYTES,
    latent_byte_offset,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention import (
    mla_decode_attention,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention_torch import (
    _decode_legacy_e4m3_fallback,
    _encode_legacy_e4m3_fallback,
    mla_decode_attention_torch_ref,
    pack_kv_rows,
    unpack_kv_row,
)

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.test_mla_decode_utils import (
    build_mla_decode,
)
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_R_DIM = 64
_C_DIM = 512
_P_MAX = 128


def _boundary_latent() -> np.ndarray:
    """Return 512 values spanning signed zero, subnormals, rounding ties, and saturation."""
    values = np.array(
        [
            -1.0e6,
            -248.0,
            -241.0,
            -240.0,
            -239.0,
            -233.0,
            -232.0,
            -224.0,
            -(2.0**-6),
            -(3.0 * 2.0**-10),
            -(2.0**-9),
            -(2.0**-10),
            -0.0,
            0.0,
            2.0**-10,
            2.0**-9,
            3.0 * 2.0**-10,
            2.0**-6,
            224.0,
            232.0,
            233.0,
            239.0,
            240.0,
            241.0,
            248.0,
            1.0e6,
        ],
        dtype=np.float32,
    )
    return np.resize(values, _C_DIM)


def _expected_quantized(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -LATENT_MAX, LATENT_MAX)
    return _decode_legacy_e4m3_fallback(_encode_legacy_e4m3_fallback(clipped))


def test_row_byte_map_is_invariant():
    byte_map = np.array([latent_byte_offset(c) for c in range(_C_DIM)])
    assert ROW_BYTES == 640
    assert ROPE_BYTES == 128
    assert LATENT_BYTES == 512
    np.testing.assert_array_equal(np.sort(byte_map), np.arange(ROPE_BYTES, ROW_BYTES))

    rope = np.arange(_R_DIM, dtype=np.float32)
    latent = np.arange(_C_DIM, dtype=np.float32) / 4.0
    logical = torch.from_numpy(np.concatenate([rope, latent])[None, :])
    packed = pack_kv_rows(logical, 1.0, _R_DIM, _C_DIM).numpy()

    expected_rope = rope.astype(ml_dtypes.bfloat16).view(np.uint8)
    np.testing.assert_array_equal(packed[0, :ROPE_BYTES], expected_rope)
    expected_latent_bits = _encode_legacy_e4m3_fallback(np.clip(latent, -LATENT_MAX, LATENT_MAX))
    np.testing.assert_array_equal(packed[0, byte_map], expected_latent_bits)


def test_legacy_e4m3_exact_bits_signed_zero_and_subnormals():
    values = np.array(
        [
            -240.0,
            -232.0,
            -(2.0**-6),
            -(3.0 * 2.0**-10),
            -(2.0**-9),
            -(2.0**-10),
            -0.0,
            0.0,
            2.0**-10,
            2.0**-9,
            3.0 * 2.0**-10,
            2.0**-6,
            232.0,
            240.0,
        ],
        dtype=np.float32,
    )
    expected_bits = np.array(
        [0xF7, 0xF6, 0x88, 0x82, 0x81, 0x80, 0x80, 0x00, 0x00, 0x01, 0x02, 0x08, 0x76, 0x77],
        dtype=np.uint8,
    )

    encoded = _encode_legacy_e4m3_fallback(values)
    np.testing.assert_array_equal(encoded, expected_bits)
    legacy_dtype = getattr(ml_dtypes, "float8_e4m3", None)
    if legacy_dtype is not None:
        np.testing.assert_array_equal(encoded, values.astype(legacy_dtype).view(np.uint8))

    decoded = _decode_legacy_e4m3_fallback(expected_bits)
    expected = np.array(
        [
            -240.0,
            -224.0,
            -(2.0**-6),
            -(2.0**-8),
            -(2.0**-9),
            -0.0,
            -0.0,
            0.0,
            0.0,
            2.0**-9,
            2.0**-8,
            2.0**-6,
            224.0,
            240.0,
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(decoded, expected)
    assert np.signbit(decoded[5])
    assert np.signbit(decoded[6])
    assert not np.signbit(decoded[7])
    assert not np.signbit(decoded[8])


def test_pack_unpack_round_trip_and_saturation():
    rope = np.linspace(-3.0, 3.0, _R_DIM, dtype=np.float32)
    latent = _boundary_latent()
    logical = torch.from_numpy(np.concatenate([rope, latent])[None, :])

    packed = pack_kv_rows(logical, 1.0, _R_DIM, _C_DIM).numpy()
    unpacked = unpack_kv_row(packed[0], 1.0, _R_DIM, _C_DIM)

    np.testing.assert_array_equal(unpacked[:_R_DIM], rope.astype(ml_dtypes.bfloat16).astype(np.float32))
    np.testing.assert_array_equal(unpacked[_R_DIM:], _expected_quantized(latent))
    assert np.isfinite(unpacked).all()


def test_append_read_and_cache_mutation_round_trip():
    """A one-key step whose selection is its own position: the written row and the attended row match."""
    latent = _boundary_latent()
    row = np.concatenate([np.zeros(_R_DIM, dtype=np.float32), latent])
    kv_row_new = torch.from_numpy(row).to(torch.bfloat16).reshape(1, 1, _R_DIM + _C_DIM)
    kv_cache = torch.zeros((1, 1, 1, ROW_BYTES), dtype=torch.uint8)

    result = mla_decode_attention_torch_ref(
        q_absorbed=torch.zeros((_P_MAX, _C_DIM // _P_MAX, 1, 1), dtype=torch.bfloat16),
        q_pe=torch.zeros((_P_MAX, 1, 1), dtype=torch.bfloat16),
        kv_cache=kv_cache,
        kv_row_new=kv_row_new,
        new_slot_mapping=torch.tensor([[0]], dtype=torch.int32),
        gather_indices=torch.zeros((1, 1, 1), dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        positions=torch.tensor([0], dtype=torch.int32),
        softmax_scale=1.0,
        kv_scale=1.0,
        spec=1,
        kv_lora_rank=_C_DIM,
        cp_degree=1,
        cp_rank=0,
    )

    expected_packed = pack_kv_rows(kv_row_new.reshape(1, -1), 1.0, _R_DIM, _C_DIM)
    torch.testing.assert_close(result["kv_cache"].reshape(-1, ROW_BYTES)[0], expected_packed[0], rtol=0, atol=0)
    expected_row = unpack_kv_row(expected_packed[0].numpy(), 1.0, _R_DIM, _C_DIM)
    torch.testing.assert_close(result["ctx"][0, 0].float(), torch.from_numpy(expected_row[_R_DIM:]), rtol=0, atol=0)
    torch.testing.assert_close(result["lse"], torch.zeros_like(result["lse"]), rtol=0, atol=0)


_TRN2_ONLY = pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])


@pytest.mark.compile_only
@_TRN2_ONLY
def test_mla_decode_trn2_lnc2_compile(test_manager: Orchestrator, platform_target: Platforms):
    """Compile the core at LNC2 with a selection that holds this step's own position."""
    inputs = build_mla_decode(
        num_seqs=1,
        spec=1,
        num_heads=8,
        kv_lora_rank=_C_DIM,
        qk_rope_dim=_R_DIM,
        num_prior=_P_MAX,
        block_size=32,
        local_rows_per_seq=32,
        global_context=32,
        cp_degree=1,
        cp_rank=0,
        dtype="bfloat16",
        current_in_selection="causal",
    )

    def output_tensor_descriptor(kernel_inputs):
        cache = kernel_inputs["kv_cache.must_alias_input"]
        return {
            "ctx": np.zeros((1, 8, _C_DIM), dtype=kernel_inputs["q_absorbed"].dtype),
            "lse": np.zeros((1, 8), dtype=np.float32),
            "kv_cache": np.zeros(cache.shape, dtype=cache.dtype),
        }

    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=mla_decode_attention,
        torch_ref=torch_ref_wrapper(mla_decode_attention_torch_ref),
        kernel_input_generator=lambda _config: inputs,
        output_tensor_descriptor=output_tensor_descriptor,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
    )
