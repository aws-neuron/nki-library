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

"""Stable, readable instruction names.

An op given no ``name=`` gets a compiler-assigned *positional* name (``I-<n>``, n = its index in
the instruction stream), so adding or removing any earlier DMA renumbers everything after it.
Passing ``name=`` makes the compiler emit ``U-<name>`` instead, which survives unrelated codegen
changes and tells in a profile which stage and which inlined instance an op belongs to.

Names must be unique within one NEFF, and sub-kernels are inlined once per instance (a layer or
a pass), so a call site's own loop indices are not sufficient on their own. The pattern is:

    set_dma_name_scope(f"p{k}_")                    # caller, once per inlined instance
    nisa.dma_copy(dst=..., src=..., name=dma_name(f"wout_w_h{h}"))   # call site

:func:`dma_name` returns ``None`` until a scope is set, and ``name=None`` is the default for every
``nisa`` op. Naming is therefore inert for any kernel that does not opt in by setting a scope,
even though the call sites live in shared code.
"""

_scope: str | None = None
# name -> how many times it has been requested in the current scope. A dict rather than a set
# because repeats are disambiguated by index instead of rejected; see dma_name().
_issued: dict[str, int] = {}


def set_dma_name_scope(scope: str | None) -> None:
    """Begin naming DMA ops under ``scope``, or pass ``None`` to stop naming them.

    Call once per inlined instance (a layer or a pass) with a scope unique to that instance.
    The duplicate-index table resets on every call: names carry the scope as a prefix, so
    uniqueness within a scope is enough to make them unique across the whole NEFF.
    """
    global _scope
    _scope = scope
    _issued.clear()


def dma_name(base: str) -> str | None:
    """Qualify ``base`` with the active scope, or return ``None`` when naming is off.

    A repeated scope+base is disambiguated by index rather than rejected: the first instance
    keeps its unsuffixed name and the Nth gets ``<name>_d<N>``. Some shared sub-kernels emit
    the same base name more than once per scope, for example a memoized gather whose name
    does not carry every part of its memo key. Trace order is deterministic for a fixed
    configuration, so every op still gets a unique and stable name.
    """
    if _scope is None:
        return None
    name = f"{_scope}{base}"
    if name not in _issued:
        _issued[name] = 1
        return name
    n = _issued[name] + 1
    # Skip indices already taken by a literal call site that happened to spell the suffixed form.
    while f"{name}_d{n}" in _issued:
        n += 1
    _issued[name] = n
    uniq = f"{name}_d{n}"
    _issued[uniq] = 1
    return uniq


# Non-DMA instructions take the same optional ``name=``; this alias names them under the same
# scope and duplicate handling.
inst_name = dma_name
