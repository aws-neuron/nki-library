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

"""Measured whole-kernel configurations for the MXFP8 MoE kernels, written by an offline config sweep.

Lookup reconstructs a fresh complete config and never tunes or writes the cache.
"""

from dataclasses import dataclass

import nki.language as nl

from ._config_helpers import MoEConfigKey
from .bwd.config import MXFP8MOEBwdConfig
from .fwd.config import MXFP8MOEFwdConfig

# Keys hold the token rows each core runs per block, not the token count, so one entry
# serves every sequence length whose blocks run those rows on each core. Entries store
# (ActiveInferenceTime in seconds of a single-block run with T == block_size, config
# record index). Schemas store shared measured fields and the order of varying fields
# in each record. Nested records use ("ref", index); input shapes are shared across
# exact keys.


@dataclass(frozen=True)
class CachedConfig(nl.NKIObject):
    """A validated config and its fastest measured ActiveInferenceTime."""

    config: MXFP8MOEFwdConfig | MXFP8MOEBwdConfig
    active_inference_time: float


# Shared measured fields and the positional field order for each record type.
_CONFIG_SCHEMAS: dict = {}

_CONFIG_RECORDS: tuple = ()

_INPUT_SHAPES: tuple = ()

# Cache values are (single-block ActiveInferenceTime in seconds, record index).
_MOE_FWD_CONFIG_CACHE: dict[MoEConfigKey, tuple[float, int]] = {}
_MOE_BWD_CONFIG_CACHE: dict[MoEConfigKey, tuple[float, int]] = {}
