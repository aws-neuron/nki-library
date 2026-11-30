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

"""Regenerates jax_random_normal_pinned.json: XLA:CPU jax.random.normal values (threefry, partitionable) at fixed
flat indices, for two keys, in float32 and bfloat16.

A value depends only on its flat index. It is JAX's own uniform + erf_inv tail on CPU applied to the threefry word
at that index (``threefry_words``), which reproduces jax.random.normal bit for bit; the script checks both claims
against jax.random.bits and jax.random.normal first. Needs jax; run from the package root with
``JAX_PLATFORMS=cpu PYTHONPATH=src:. python test/integration/nkilib/experimental/jax_random/make_pinned_goldens.py``
(it builds a 2**32 + 16 element array).
"""

import json
import pathlib

import ml_dtypes
import numpy as np
from nkilib.experimental.jax_random.jax_random_normal_torch import threefry_words

KEYS = ((0, 42), (0xDEADBEEF, 0x12345678))
_BF16 = ml_dtypes.bfloat16


def _tails(jax, jnp):
    """XLA's float32 and bfloat16 uniform + erf_inv tails of jax.random.normal, as functions of the words."""

    @jax.jit
    def tail_float32(words):
        u = jax.lax.bitcast_convert_type((words >> 9) | jnp.uint32(0x3F800000), jnp.float32) - 1.0
        lo = jnp.float32(np.nextafter(np.float32(-1), np.float32(0)))
        return jnp.float32(np.sqrt(2)) * jax.lax.erf_inv(jnp.maximum(lo, u * (jnp.float32(1) - lo) + lo))

    @jax.jit
    def tail_bfloat16(words):
        mantissa = ((words & jnp.uint32(0xFF)).astype(jnp.uint16) >> 1) | jnp.uint16(0x3F80)
        u = jax.lax.bitcast_convert_type(mantissa, jnp.bfloat16) - jnp.bfloat16(1)
        lo = jnp.bfloat16(np.nextafter(np.array(-1, _BF16), np.array(0, _BF16)))
        return jnp.bfloat16(np.sqrt(2)) * jax.lax.erf_inv(jnp.maximum(lo, u * (jnp.bfloat16(1) - lo) + lo))

    return tail_float32, tail_bfloat16


def _indices() -> list[int]:
    spans = [
        (0, 64),
        ((1 << 20) - 8, (1 << 20) + 8),
        (9437184 - 16, 9437184),
        ((1 << 26) - 16, 1 << 26),
        ((1 << 31) - 8, (1 << 31) + 8),
        ((1 << 32) - 16, (1 << 32) + 16),
        ((1 << 32) + (1 << 22) - 16, (1 << 32) + (1 << 22)),
        ((1 << 33) - 16, 1 << 33),
    ]
    return sorted({i for start, stop in spans for i in range(start, stop)})


def _check_words(jax, jnp) -> None:
    for k0, k1 in KEYS:
        n = 1 << 24
        key = jax.random.wrap_key_data(jnp.array([k0, k1], jnp.uint32))
        jax_words = np.asarray(jax.random.bits(key, (n,), jnp.uint32))
        assert np.array_equal(jax_words, threefry_words((k0, k1), np.arange(n, dtype=np.uint64)))  # noqa: S101
    across = np.arange((1 << 32) - 16, (1 << 32) + 16)
    for k in KEYS:
        key = jax.random.wrap_key_data(jnp.array(k, jnp.uint32))
        jax_words = np.asarray(jax.random.bits(key, ((1 << 32) + 16,), jnp.uint32))[across]
        assert np.array_equal(jax_words, threefry_words(k, across.astype(np.uint64)))  # noqa: S101


def main() -> None:
    import jax  # ty: ignore[unresolved-import]
    import jax.numpy as jnp  # ty: ignore[unresolved-import]

    _check_words(jax, jnp)
    _tail_float32, _tail_bfloat16 = _tails(jax, jnp)
    indices = _indices()
    pinned = {"jax_version": jax.__version__, "indices": indices, "keys": {}}
    for k0, k1 in KEYS:
        words = jnp.asarray(threefry_words((k0, k1), np.array(indices, dtype=np.uint64)))
        pinned["keys"][f"{k0:08x}_{k1:08x}"] = {
            "float32_bits": [int(v) for v in np.asarray(_tail_float32(words)).view(np.uint32)],
            "bfloat16_bits": [int(v) for v in np.asarray(_tail_bfloat16(words)).view(np.uint16)],
        }
    full = [i for i in indices if i < (1 << 26)]
    first = f"{KEYS[0][0]:08x}_{KEYS[0][1]:08x}"
    for dtype, field, bits in ((jnp.float32, "float32_bits", np.uint32), (jnp.bfloat16, "bfloat16_bits", np.uint16)):
        key = jax.random.wrap_key_data(jnp.array(KEYS[0], jnp.uint32))
        normal = np.asarray(jax.random.normal(key, (1 << 26,), dtype)).view(bits)
        expected = np.array(pinned["keys"][first][field][: len(full)], dtype=bits)
        assert np.array_equal(normal[full], expected)  # noqa: S101
    path = pathlib.Path(__file__).with_name("jax_random_normal_pinned.json")
    path.write_text(json.dumps(pinned, indent=1) + "\n")


if __name__ == "__main__":
    main()
