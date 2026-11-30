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

"""Read whole-kernel configs without overriding the caller's preset fields.

An exact key hit is usable only when every preset non-key field agrees with the
cached config.
"""

from dataclasses import fields, is_dataclass, replace

from ..matmul_mxfp8.matmul_mxfp8_config import MatmulMxfp8KernelConfig
from ..mxfp_utils.mxfp8_utils.common_dataclasses import LncShardingMode
from . import _best_config_cache
from ._config_codec import decode_config
from ._config_helpers import BWD_PHASE_NAMES, FWD_PHASE_NAMES, copy_config, make_moe_config_key
from .bwd.config import MXFP8MOEBwdConfig
from .fwd.config import MXFP8MOEFwdConfig

# A conflict rejects the entire cached config. Misses and conflicts return None so the
# kernel continues its normal default resolution.


def _preset_fields_match(preset, cached):
    # Unset tuning choices are resolved after lookup; explicit False/enums remain presets.
    if preset == None:
        # Packing remains enabled unless the caller supplies a phase override.
        return not isinstance(cached, MatmulMxfp8KernelConfig) or cached.enable_scale_packing
    if is_dataclass(preset):
        if not isinstance(cached, type(preset)):
            return False
        if not isinstance(preset, (MXFP8MOEFwdConfig, MXFP8MOEBwdConfig, MatmulMxfp8KernelConfig)):
            return preset == cached
        for field in fields(preset):
            value = getattr(preset, field.name)
            # Biases and the accumulation dtype do not change the tiling. A phase's block
            # configs replace the cache's phase for their sizes, so never constrain it.
            moe_config = isinstance(preset, (MXFP8MOEFwdConfig, MXFP8MOEBwdConfig))
            if moe_config and (field.name in ("bias", "accumulation_dtype") or field.name.endswith("_block_configs")):
                continue
            if isinstance(preset, MatmulMxfp8KernelConfig):
                # Zero dimensions and AUTO sharding are unresolved phase facts.
                if field.name in ("M", "K", "N") and value == 0:
                    continue
                if field.name == "lnc_sharding" and value == LncShardingMode.AUTO:
                    continue
            if not _preset_fields_match(value, getattr(cached, field.name)):
                return False
        return True
    if isinstance(preset, tuple):
        if not isinstance(cached, tuple) or len(preset) != len(cached):
            return False
        for lhs, rhs in zip(preset, cached):
            if not _preset_fields_match(lhs, rhs):
                return False
        return True
    return preset == cached


def _lookup_config(key, user_config, cache, backward):
    entry = cache.get(key)
    if entry == None:
        return None
    cached = decode_config(entry[1], _best_config_cache._CONFIG_SCHEMAS, _best_config_cache._CONFIG_RECORDS)
    if make_moe_config_key(key.input_shape, key.weight_dtype, cached, backward) != key:
        return None
    if not _preset_fields_match(user_config, cached):
        return None
    cached.bias = user_config.bias
    cached.accumulation_dtype = user_config.accumulation_dtype
    return cached


def get_cached_moe_fwd_config(key, user_config):
    """Return a fresh compatible forward config, or None on miss/conflict."""
    return _lookup_config(key, user_config, _best_config_cache._MOE_FWD_CONFIG_CACHE, False)


def get_cached_moe_bwd_config(key, user_config):
    """Return a fresh compatible backward config, or None on miss/conflict."""
    return _lookup_config(key, user_config, _best_config_cache._MOE_BWD_CONFIG_CACHE, True)


def get_cached_moe_block_configs(key, config, user_config, rows_per_core, backward):
    """Map each block size with a compatible entry to that entry's config.

    ``rows_per_core`` maps each block size to the rows each core runs for it, which
    keys its entry. A shortened block runs the phase configs measured at its own
    per-core rows. Every non-phase field of ``config`` (the kernel's config after its
    own lookup) is a preset, so a hit only differs from ``config`` in its phases; the
    caller's phase presets still apply. Sizes without a compatible entry are left out.
    """
    cache = _best_config_cache._MOE_BWD_CONFIG_CACHE if backward else _best_config_cache._MOE_FWD_CONFIG_CACHE
    presets = copy_config(config)
    for name in BWD_PHASE_NAMES if backward else FWD_PHASE_NAMES:
        setattr(presets, name, getattr(user_config, name))
    configs = {}
    for block_size, core_rows in rows_per_core.items():
        block_key = replace(key, input_shape=replace(key.input_shape, rows_per_core=core_rows))
        cached = _lookup_config(block_key, presets, cache, backward)
        if cached != None:
            configs[block_size] = cached
    return configs
