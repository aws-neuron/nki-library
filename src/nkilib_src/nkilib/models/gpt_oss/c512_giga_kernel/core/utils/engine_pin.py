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

"""Opt-in engine pins for the c512 gigakernel (``VLLM_NEURON_MEGA_ENGINE_PIN_REF=1``).

Some call sites leave the engine (or the DMA descriptor mode) to the compiler. Newer compilers balance
those ops across Vector / Scalar / GpSimd differently than the toolchain the kernel's schedule and SBUF
pins were tuned on. With the knob on, these call sites pass the engine that toolchain chose:

- ``ref_engine(e)``: ``e`` when on, else ``nisa.engine.unknown`` (the call's default).
- ``ref_dge_mode(m)``: ``m`` when on, else ``nisa.dge_mode.unknown`` (the call's default).
- ``engine_pin_ref()``: whether the knob is on, for call sites that switch instruction form
  (``tensor_scalar`` multiply/add by a per-partition scalar -> ``activation(copy, scale=/bias=)`` on
  the Scalar engine, which computes the same fp32 result).

Off (default) every call site passes exactly what it passed before, so the traced kernel is unchanged.
"""

import os

import nki.isa as nisa

_ENV = "VLLM_NEURON_MEGA_ENGINE_PIN_REF"


def engine_pin_ref() -> bool:
    """True when VLLM_NEURON_MEGA_ENGINE_PIN_REF=1."""
    return os.environ.get(_ENV, "0") == "1"


def ref_engine(engine):
    """``engine`` when the knob is on, else ``nisa.engine.unknown`` (compiler choice)."""
    return engine if engine_pin_ref() else nisa.engine.unknown


def ref_dge_mode(dge_mode):
    """``dge_mode`` when the knob is on, else ``nisa.dge_mode.unknown`` (compiler choice)."""
    return dge_mode if engine_pin_ref() else nisa.dge_mode.unknown
