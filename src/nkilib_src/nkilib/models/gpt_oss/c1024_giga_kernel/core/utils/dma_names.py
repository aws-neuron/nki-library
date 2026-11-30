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

"""Stable instruction names for DMA-order-constraint pinning.

A DMA-order constraint file (``--dma-order-constraint-file``) identifies each op by its BIR
instruction name. An op given no ``name=`` gets a compiler-assigned *positional* name (``I-<n>``,
n = its index in the instruction stream), so adding or removing any earlier DMA renumbers
everything after it: a tuned schedule then still "matches" but binds to different instructions.
Passing ``name=`` makes the compiler emit ``U-<name>`` instead, which survives unrelated codegen
changes.

Names must be unique within one NEFF, and subkernels are inlined once per decoder layer, so a
call site's own loop indices are not sufficient on their own. The pattern is:

    set_dma_name_scope(f"L{layer_idx}_")            # caller, once per layer
    nisa.dma_copy(dst=..., src=..., name=dma_name(f"wout_w_h{h}"))   # call site

:func:`dma_name` returns ``None`` until a scope is set, and ``name=None`` is the default for every
``nisa`` op. Naming is therefore inert for any kernel that does not opt in by setting a scope,
even though the call sites live in shared code.
"""

import os

from .kernel_assert import kernel_assert

_scope: str | None = None
_issued: set[str] = set()
# Instruction handles published by one call site for another to depend on (see
# record_schedule_handle). Scoped exactly like the names: cleared on every scope change, so a
# consumer can only ever wait on a producer from its OWN layer.
_sched_handles: dict = {}


def set_dma_name_scope(scope: str | None) -> None:
    """Begin naming DMA ops under ``scope``, or pass ``None`` to stop naming them.

    Call once per inlined instance (per decoder layer) with a scope unique to that instance.
    Duplicate detection resets on every call: names carry the scope as a prefix, so uniqueness
    within a scope is enough to make them unique across the whole NEFF. The schedule-handle
    registry resets with it for the same reason.
    """
    global _scope
    _scope = scope
    _issued.clear()
    _sched_handles.clear()


def record_schedule_handle(role: str, inst) -> None:
    """Publish ``inst`` (an ``nki.isa`` op's returned ``NkiInstruction``) under ``role``.

    Lets a call site in one subkernel add ``consumer.depends_on(producer)`` against an instruction
    emitted by a different subkernel, without threading the handle through every signature in
    between (c128 does the latter with ``schedule_handles``). The FIRST record per role per scope
    wins: a role such as the K-cache load is emitted once per fold/batch, and the one a consumer
    wants to wait on is the first. ``None`` is ignored, since some ``nisa`` paths return nothing.
    """
    if inst is not None and role not in _sched_handles:
        _sched_handles[role] = inst


def get_schedule_handle(role: str):
    """Return the handle recorded for ``role`` in the current scope, or ``None``."""
    return _sched_handles.get(role)


def get_dma_name_scope() -> str | None:
    """Return the active scope, or ``None`` when DMA naming is off."""
    return _scope


def dma_name(base: str) -> str | None:
    """Qualify ``base`` with the active scope, or return ``None`` when naming is off.

    Raises when a scope+base pair repeats: two ops sharing a name is exactly the silent
    mis-binding that naming exists to prevent, so it fails the trace instead.
    """
    if _scope is None:
        return None
    name = f"{_scope}{base}"
    kernel_assert(
        name not in _issued,
        f"duplicate DMA instruction name {name!r}: the call site needs another index to tell its "
        f"instances apart, otherwise a DMA-order constraint on this name binds to an arbitrary one",
    )
    _issued.add(name)
    return name


# Non-DMA instructions (matmul, activation, tensor ops, ...) take the same optional ``name=`` and
# get the same positional ``I-<n>`` treatment when unnamed. Naming them uses the identical scope +
# duplicate guard, so this is a semantic alias, not a second namespace: a DMA and a compute op can
# never collide on one base within a layer.
inst_name = dma_name


def inst_names_on() -> bool:
    """Whether ``VLLM_NEURON_MEGA_INST_NAMES=1``: name the instructions a total-order lock binds by position.

    The NKI scheduling API (``with_schedule`` edges and moves) refers to instructions by name only, so an op left
    positional (``I-<n>``) cannot be ordered through it. With the knob on, the kernel's prologue (mask build, first
    loads) runs under the ``P_`` scope and the remaining unnamed call sites pass a name. Read at trace time.
    Default off: the program is unchanged, but its unnamed ops keep the positional names a JSON lock binds to.
    """
    return os.environ.get("VLLM_NEURON_MEGA_INST_NAMES", "") == "1"


def opt_inst_name(base: str) -> str | None:
    """:func:`inst_name` when :func:`inst_names_on`, else ``None`` (the call site's previous, positional form)."""
    return inst_name(base) if inst_names_on() else None
