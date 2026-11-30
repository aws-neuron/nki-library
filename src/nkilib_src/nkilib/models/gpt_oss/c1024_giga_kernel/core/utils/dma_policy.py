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

"""Trace-time DMA issue policy for the c512 gigakernel.

A policy file maps DMA *names* (the names given to ``nisa.dma_copy(..., name=dma_name(...))``, i.e.
``<scope><base>`` such as ``L3_wout_bias_broadcast_load``) to how the DMA is issued: the descriptor
generation mode (``none`` / ``hwdge`` / ``swdge``) and the issuing engine (``sync`` / ``scalar`` /
``gpsimd``). The kernel keeps declaring *what* to move at every call site; the policy decides *how*.
This is the interface a schedule/engine solver writes to, and it produces the same NEFF as editing
the call sites by hand.

Policy file (JSON)::

    {
      "version": 1,
      "rules": [
        {"match": "L*_wout_w_h*",                 "dge_mode": "hwdge", "engine": "sync"},
        {"match": "L*_wout_bias_broadcast_load",   "dge_mode": "hwdge", "engine": "sync"},
        {"match": "L*_kv_k_packed_*",              "note": "indirect: left alone"}
      ]
    }

Rules are tried in order; the first whose ``match`` (fnmatch glob) fits the name wins. A rule only
sets keys the call site did not set itself (a call that passes ``dge_mode=swdge`` for an indirect
gather is never overridden). ``engine`` implies ``dge_mode=hwdge`` unless given. Unmatched names are
issued exactly as written in the kernel.

Override rules (r15_queue): ``"force": true`` lets a dma_copy rule replace the call site's own engine /
dge_mode (e.g. move a DMA that the kernel pins to the Sync HWDGE queue onto a static-descriptor queue with
``"dge_mode": "none"``; the call-site ``engine`` is dropped then, since ``engine`` requires hwdge).
``"priority": 0..3`` sets the DMA QoS priority (NeuronCore-v4+, lower = higher priority). Rules without
these keys behave exactly as before. ``"transpose": true`` also applies the rule's dge_mode / priority to
``nisa.dma_transpose`` calls of that name (always forced; dma_transpose takes no engine).

Compute-op rules: a rule with ``"op": "tensor_copy" | "memset" | "tensor_tensor" | "tensor_scalar"``
sets ``engine`` on the correspondingly named ``nisa.<op>`` call (matched on its ``name=`` from
``inst_name``) when the call site left the engine unspecified. Legality (PSUM operands, dtype
support) is the policy author's responsibility; the compiler's verifier rejects illegal moves at
compile time. Every such move is a pure re-placement of the same arithmetic — copies, memsets and
integer ops are bit-identical on any engine; floating-point ops must be checked bitwise on hardware.

Enable with ``VLLM_NEURON_MEGA_DMA_POLICY=/path/to/policy.json``; the decode kernel installs the
hook for the duration of its trace and removes it afterwards. ``report()`` returns which rules fired
on which names so a verifier can fail the build on rules that matched nothing.
"""

import fnmatch
import json
import os
from typing import Any

import nki.isa as nisa

from .dma_names import get_dma_name_scope

_ENV = "VLLM_NEURON_MEGA_DMA_POLICY"

_rules: list[dict[str, Any]] = []
_hits: dict[str, list[str]] = {}  # rule match -> names it fired on
_orig_dma_copy = None
_orig_dma_transpose = None
_installed = False
COMPUTE_OPS = ("tensor_copy", "memset", "tensor_tensor", "tensor_scalar")
_orig_ops: dict[str, Any] = {}


def _to_dge_mode(v: str):
    return getattr(nisa.dge_mode, v)


def _to_engine(v: str):
    return getattr(nisa.engine, v)


def load(path: str) -> int:
    """Load a policy file. Returns the number of rules."""
    global _rules, _hits
    with open(path) as f:
        doc = json.load(f)
    rules = doc["rules"] if isinstance(doc, dict) else doc
    _rules = []
    for r in rules:
        if "match" not in r:
            raise ValueError(f"policy rule without 'match': {r}")
        kw = {}
        op = r.get("op", "dma_copy")
        if op == "dma_copy":
            if "engine" in r:
                kw["engine"] = _to_engine(r["engine"])
                kw["dge_mode"] = _to_dge_mode(r.get("dge_mode", "hwdge"))
            elif "dge_mode" in r:
                kw["dge_mode"] = _to_dge_mode(r["dge_mode"])
            if "priority" in r:
                kw["priority"] = int(r["priority"])
            if r.get("force"):
                kw["_force"] = True
        elif op in COMPUTE_OPS:
            kw["engine"] = _to_engine(r["engine"])
        else:
            raise ValueError(f"policy rule with unknown op {op!r}: {r}")
        _rules.append({"match": r["match"], "op": op, "kwargs": kw, "transpose": bool(r.get("transpose"))})
    _hits = {r["match"]: [] for r in _rules}
    return len(_rules)


def kwargs_for(name: str, op: str = "dma_copy") -> dict[str, Any]:
    """Issue kwargs for an instruction name and op kind (empty when no rule matches)."""
    for r in _rules:
        if r["op"] == op and fnmatch.fnmatchcase(name, r["match"]):
            _hits[r["match"]].append(name)
            return dict(r["kwargs"])
    return {}


def _policy_dma_copy(*args, **kwargs):
    name = kwargs.get("name")
    if name and _rules:
        extra = kwargs_for(name)
        if not extra:
            # call sites that name DMAs without dma_name() lack the layer scope the profile shows
            scope = get_dma_name_scope()
            if scope and not name.startswith(scope):
                extra = kwargs_for(scope + name)
        if extra.pop("_force", False):
            # forced rule: replace the call site's engine / dge_mode (engine= is only legal with hwdge)
            kwargs.update(extra)
            if kwargs.get("dge_mode", nisa.dge_mode.unknown) != nisa.dge_mode.hwdge and "engine" not in extra:
                kwargs.pop("engine", None)
            extra = {}
        for k, v in extra.items():
            # never override an explicit call-site decision
            if (
                k not in kwargs
                or kwargs[k] is None
                or kwargs[k] == nisa.dge_mode.unknown
                or kwargs[k] == nisa.engine.unknown
            ):
                kwargs[k] = v
    return _orig_dma_copy(*args, **kwargs)


def install_from_env() -> bool:
    """Install the hook if the env var names a policy file. Returns True when installed."""
    path = os.environ.get(_ENV, "")
    if not path:
        return False
    load(path)
    return install()


def _make_policy_op(op: str, orig):
    def wrapped(*args, **kwargs):
        name = kwargs.get("name")
        if name and _rules:
            extra = kwargs_for(name, op)
            if extra and kwargs.get("engine", nisa.engine.unknown) == nisa.engine.unknown:
                kwargs["engine"] = extra["engine"]
        return orig(*args, **kwargs)

    return wrapped


def _policy_dma_transpose(*args, **kwargs):
    # dma_transpose has no engine= parameter: only dge_mode / priority from dma_copy rules that set
    # "transpose": true (so existing dma_copy-only policies leave transposes untouched).
    name = kwargs.get("name")
    if name and _rules:
        extra = {}
        for r in _rules:
            if r["op"] == "dma_copy" and r.get("transpose") and fnmatch.fnmatchcase(name, r["match"]):
                _hits[r["match"]].append(name)
                extra = {k: v for k, v in r["kwargs"].items() if k in ("dge_mode", "priority")}
                break
        kwargs.update(extra)
    return _orig_dma_transpose(*args, **kwargs)


def install() -> bool:
    global _orig_dma_copy, _orig_dma_transpose, _installed
    if _installed:
        return True
    _orig_dma_copy = nisa.dma_copy
    nisa.dma_copy = _policy_dma_copy
    if any(r.get("transpose") for r in _rules):
        _orig_dma_transpose = nisa.dma_transpose
        nisa.dma_transpose = _policy_dma_transpose
    if any(r["op"] in COMPUTE_OPS for r in _rules):
        for op in COMPUTE_OPS:
            _orig_ops[op] = getattr(nisa, op)
            setattr(nisa, op, _make_policy_op(op, _orig_ops[op]))
    _installed = True
    return True


def uninstall() -> None:
    global _installed
    if _installed:
        nisa.dma_copy = _orig_dma_copy
        if _orig_dma_transpose is not None:
            nisa.dma_transpose = _orig_dma_transpose
        for op, orig in _orig_ops.items():
            setattr(nisa, op, orig)
        _orig_ops.clear()
        _installed = False


def finish_from_env() -> None:
    """Write the rule report (if ``VLLM_NEURON_MEGA_DMA_POLICY_REPORT`` is set) and remove the hook."""
    if not _installed:
        return
    rep = os.environ.get(_ENV + "_REPORT", "")
    if rep:
        with open(rep, "w") as f:
            json.dump(report(), f, indent=1)
    uninstall()


def report() -> dict[str, Any]:
    """Rules and the names each fired on; 'unused' lists rules that matched nothing."""
    return {"hits": dict(_hits), "unused": [m for m, names in _hits.items() if not names]}
