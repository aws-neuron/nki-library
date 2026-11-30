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

"""Issue-order moves for the spec GK through the nki scheduling API.

The c128 and c512 GKs pin their DMA issue order with a JSON constraint file, which also disables the
backend's DMA prefetch passes (about 4 % on this kernel). This kernel adds the one ordering edge it needs
per instruction, ``NkiInstruction.depends_on(target, kind=nisa.dependency.schedule)``, and leaves the rest to the
compiler.

``install()`` wraps the DMA and collective constructors so every named op lands in ``dma_names.handles()``
(collectives as ``<scope>ag<n>`` / ``<scope>rs<n>``); ``apply()`` runs after the layer loop and performs three moves,
all bitwise neutral:

- ``kprior_after_ag0``: all but the first two K-prior gathers of a layer behind its attention-input AllGather, whose
  GpSimd trigger otherwise waits ~8 us behind their descriptor generation.
- ``aff_slice_after_ag2``: the MoE affinity rank-slice DMA behind the quant AllGather, which its descriptor generation
  otherwise delays.
- ``down_bias_after_ag1``: the three down-bias PE broadcasts behind the affinity AllGather instead of in front of the
  norm and the router.

The moves bind each layer's AllGathers by index. A caller that passes ``x_first_full`` (the vLLM serving path) gives
layer 0 no attention-input AllGather, so its gathers record as ``ag0`` = affinity and ``ag1`` = quant. Layer 0's
down-bias broadcasts then follow its quant AllGather; with no ``ag2``, its affinity slice stays where it is. The K-prior
move skips such a layer: its ``ag0`` is traced after the attention, so an edge from a K-prior gather to it would close a
cycle (the trace fails MLIR verification).

The moves need ``nisa.dependency`` (compiler-only edges). nki builds without it (an nki 0.7 build whose
``depends_on()`` takes no kind and lowers to a hardware semaphore wait) skip every move and trace the plain kernel.
"""

import re as _re

import nki.collectives as ncc
import nki.isa as nisa

from ...core.utils.dma_names import get_dma_name_scope, handles, record

# K-prior gathers per layer that stay ahead of the attention-input AllGather (the c128 schedule's count).
_KPRIOR_KEEP = 2
_installed: dict[str, object] = {}
_cc_counts: dict[str, int] = {}


def enabled() -> bool:
    """Whether this nki can express a compiler-only edge."""
    return getattr(nisa, "dependency", None) is not None


def _wrap_named(mod, attr):
    orig = getattr(mod, attr)

    def wrapped(*args, **kwargs):
        h = orig(*args, **kwargs)
        return record(kwargs.get("name"), h)

    wrapped.__wrapped_orig__ = orig  # type: ignore[attr-defined]
    setattr(mod, attr, wrapped)
    _installed[f"{mod.__name__}.{attr}"] = (mod, attr, orig)


def _wrap_collective(attr, tag):
    """Collectives carry no name in this kernel: record them as <scope><tag><n> in trace order."""
    orig = getattr(ncc, attr)

    def wrapped(*args, **kwargs):
        h = orig(*args, **kwargs)
        scope = get_dma_name_scope()
        if scope is not None:
            key = f"{scope}{tag}"
            n = _cc_counts.get(key, 0)
            _cc_counts[key] = n + 1
            record(f"{key}{n}", h)
        return h

    setattr(ncc, attr, wrapped)
    _installed[f"{ncc.__name__}.{attr}"] = (ncc, attr, orig)


def install() -> None:
    """Start recording named ops. Call once at kernel entry (after the trace state reset)."""
    if _installed or not enabled():
        return
    _cc_counts.clear()
    _wrap_named(nisa, "dma_copy")
    _wrap_named(nisa, "dma_transpose")
    _wrap_named(nisa, "nc_matmul")
    _wrap_collective("all_gather", "ag")
    _wrap_collective("reduce_scatter", "rs")


def uninstall() -> None:
    for mod, attr, orig in _installed.values():
        setattr(mod, attr, orig)
    _installed.clear()
    _cc_counts.clear()


def _find(table, pattern):
    """Handles whose name matches ``pattern`` (full match), in trace order."""
    rx = _re.compile(pattern)
    return [(n, h) for n, h in table.items() if rx.fullmatch(n)]


def _first(table, pattern):
    f = _find(table, pattern)
    return f[0] if f else None


def _kprior_after_ag0(table, num_layers):
    """All but the first ``_KPRIOR_KEEP`` K-prior gathers of each layer get an edge after the layer's first
    AllGather (the attention-input gather), so its trigger is issued before their descriptors are generated. A layer
    whose first AllGather is traced after its K-prior gathers has no attention-input AllGather and is skipped."""
    pos = {name: k for k, name in enumerate(table)}
    n = 0
    for i in range(num_layers):
        ag0 = _first(table, rf"L{i}_ag0")
        kprior = _find(table, rf"(L{i}_)?attn_L{i}_k_prior_.*")
        if not ag0 or not kprior or pos[kprior[0][0]] < pos[ag0[0]]:
            continue
        for _, h in kprior[_KPRIOR_KEEP:]:
            h.depends_on(ag0[1], kind=nisa.dependency.schedule)
            n += 1
    return n


def _after_collective(table, num_layers, pattern, cc):
    """Give every handle of layer i whose name matches ``pattern`` an edge after the layer's collective ``cc``
    (``ag0`` = the attention-input AllGather, ``ag1`` = the affinity AllGather, ``ag2`` = the quant AllGather)."""
    n = 0
    for i in range(num_layers):
        tgt = _first(table, rf"L{i}_{cc}")
        if not tgt:
            continue
        for _, h in _find(table, rf"L{i}_{pattern}"):
            h.depends_on(tgt[1], kind=nisa.dependency.schedule)
            n += 1
    return n


def _aff_slice_after_ag2(table, num_layers):
    return _after_collective(table, num_layers, r"moe_affinity_hbm_load(_d\d+)?", "ag2")


def _down_bias_after_ag1(table, num_layers):
    return _after_collective(table, num_layers, r"down_bias_bc_matmul_e\d+_h\d+(_d\d+)?", "ag1")


# Applied in this order.
_MOVES = (
    ("kprior_after_ag0", _kprior_after_ag0),
    ("aff_slice_after_ag2", _aff_slice_after_ag2),
    ("down_bias_after_ag1", _down_bias_after_ag1),
)


def apply(num_layers: int) -> None:
    """Perform the moves over the recorded handles, then stop recording. Prints one line per move with the number of
    instructions moved (trace-time stdout)."""
    if not enabled():
        print("[spec_schedule] this nki has no nisa.dependency (compiler-only edges): moves skipped")
        return
    try:
        table = handles()
        print(f"[spec_schedule] {len(table)} named instructions recorded over {num_layers} layers")
        for name, move in _MOVES:
            print(f"[spec_schedule] move {name}: {move(table, num_layers)} instructions")
    finally:
        uninstall()
