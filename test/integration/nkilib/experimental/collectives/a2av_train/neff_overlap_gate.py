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
"""Write-only HBM buffer gate for a compiled NKI kernel.

neuronx-cc 2.0.414409 can place an HBM buffer that is written and never read at the address of a
buffer that is live while it is written, and the writes then clobber that buffer (see
``a2av_moe_chunked``). Whether such a buffer lands on a live one depends on the layout (it did at
one receive capacity and not at others), so the gate fails on any write-only buffer, wherever it
was placed:

1. Write-only buffers come from the kernel's ``module.mlir``: internal ``shared_hbm`` allocations
   that some operation writes (``dst``/``dsts`` operand) and no operation reads (any other
   operand: ``src``, ``metadata``, indices, ...), over the functions of all logical cores. Kernel
   results and ``core_barrier`` operands do not count.
2. For the failure message, each one is located in ``sgNN/def.json`` of the NEFF (a 1024-byte
   header, then a gzip tar) with the buffers it overlaps. Buffers allocated inside a loop keep
   their names there; kernel-scope buffers appear as ``nki_shared_scratch_N``, which are matched
   in order to the kernel-scope allocations of ``module.mlir`` when every shape and size agrees.

Limitation: the gate checks that each buffer has a read, not that its last access is a read. A
buffer read before a later write still passes; the kernels order each keep-live read after the
buffer's last write explicitly.
"""

import io
import json
import os
import re
import tarfile
from dataclasses import dataclass

NEFF_HEADER_BYTES = 1024
_DEF_MEMBER = re.compile(r"(?:^|/)(sg\d+)/def\.json$")
_INSTANCE_PREFIX = re.compile(r"^inst__I-\d+-\d+:")
_SG_SUFFIX = re.compile(r"_sg\d{4}(\{\d+\})?$")
_FUNC_SPLIT = re.compile(r"\n\s*func\.func ")
_DEFINITION = re.compile(r"^\s*(%[\w]+) = ")
_HBM_ALLOC = re.compile(r"= nisa\.alloc[^\n]*#nisa\.mem<shared_hbm>>[^\n]*?loc\((?:\"([^\"]+)\")?")
_OPERATION = re.compile(r"nisa\.(\w+)\(")
_HBM_OPERAND = re.compile(r"(\w+)<[^=]*?>=(?:view\()?memref<[^>]*#nisa\.mem<shared_hbm>>>?\s+(%[\w]+)")
_RETURN = re.compile(r"^\s*return (.*?) :")
_KERNEL_SCOPE_ALLOC = re.compile(
    r"^    (%[\w]+) = nisa\.alloc[^:]*: memref<([0-9x]+)x(\w+), #nisa\.mem<shared_hbm>>[^\n]*?loc\((?:\"([^\"]+)\")?"
)
_SCRATCH = re.compile(r"^nki_shared_scratch_(\d+)$")
_DTYPE_BYTES = {"bf16": 2, "f16": 2, "f32": 4, "i32": 4, "ui32": 4, "i16": 2, "ui16": 2, "i8": 1, "ui8": 1}
_WRITE_ROLES = frozenset({"dst", "dsts"})
UNNAMED = "<unnamed>"


@dataclass(frozen=True)
class HbmBuffer:
    """One HBM variable of a NEFF subgraph: ``[start, start + size)`` in ``space``."""

    name: str
    space: str
    start: int
    size: int
    rows: int = 0

    @property
    def end(self) -> int:
        return self.start + self.size


def buffer_name(var_name: str) -> str:
    """Variable name without the instance prefix and the subgraph suffix."""
    return _SG_SUFFIX.sub("", _INSTANCE_PREFIX.sub("", var_name))


def buffers_from_def(def_json: dict) -> list[HbmBuffer]:
    """HBM variables with a backing offset, from a parsed ``def.json``."""
    buffers = []
    for var_name, var in def_json.get("var", {}).items():
        if "backing_variable_off" not in var or "size" not in var:
            continue
        buffers.append(
            HbmBuffer(
                name=buffer_name(var_name),
                space=str(var.get("backing_variable", var.get("type"))),
                start=int(var["backing_variable_off"]),
                size=int(var["size"]),
                rows=int((var.get("shape") or [0])[0]),
            )
        )
    return buffers


def read_neff_buffers(neff_path: str) -> dict[str, list[HbmBuffer]]:
    """HBM variables of every subgraph of the NEFF at ``neff_path``, keyed by subgraph."""
    with open(neff_path, "rb") as f:
        payload = f.read()[NEFF_HEADER_BYTES:]
    result = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        for member in tar.getmembers():
            match = _DEF_MEMBER.search(member.name)
            fileobj = tar.extractfile(member) if match and member.isfile() else None
            if match and fileobj is not None:
                result[match.group(1)] = buffers_from_def(json.load(fileobj))
    if not result:
        raise ValueError(f"no sgNN/def.json in {neff_path}")
    return result


def write_only_hbm_buffers(module_mlir: str) -> list[str]:
    """Names of internal shared-HBM allocations that are written and never read.

    SSA names are resolved to the latest definition above the use. Unnamed allocations are
    reported as ``UNNAMED`` when written and never read.
    """
    roles: dict[str, set[str]] = {}
    for function in _FUNC_SPLIT.split(module_mlir)[1:]:
        current: dict[str, str] = {}
        unnamed = 0
        for line in function.split("\n"):
            definition = _DEFINITION.match(line)
            alloc = _HBM_ALLOC.search(line) if definition else None
            if definition:
                current.pop(definition.group(1), None)
            if alloc and definition:
                key = alloc.group(1) or f"{UNNAMED}#{unnamed}"
                unnamed += 0 if alloc.group(1) else 1
                current[definition.group(1)] = key
                roles.setdefault(key, set())
                continue
            returned = _RETURN.match(line)
            if returned:
                for ref in returned.group(1).replace(" ", "").split(","):
                    if ref in current:
                        roles[current[ref]].add("returned")
                continue
            operation = _OPERATION.search(line)
            if not operation or operation.group(1) == "core_barrier":
                continue
            for role, ref in _HBM_OPERAND.findall(line):
                if ref in current:
                    roles[current[ref]].add("write" if role in _WRITE_ROLES else "read")
    return sorted(UNNAMED if key.startswith(UNNAMED) else key for key, seen in roles.items() if seen == {"write"})


def kernel_scope_hbm_allocations(module_mlir: str) -> list[tuple[str, int, int]]:
    """``(name, rows, bytes)`` of the internal kernel-scope shared-HBM allocations, in order.

    Kernel scope is the body of the first kernel function outside any loop; kernel results are
    left out. Unnamed allocations get the name ``UNNAMED``.
    """
    function = _FUNC_SPLIT.split(module_mlir)[1]
    allocations, returned = [], set()
    for line in function.split("\n"):
        match = _KERNEL_SCOPE_ALLOC.match(line)
        if match:
            ssa, dims, dtype, name = match.groups()
            shape = [int(d) for d in dims.split("x")]
            count = 1
            for d in shape:
                count *= d
            allocations.append((ssa, name or UNNAMED, shape[0], count * _DTYPE_BYTES.get(dtype, 0)))
        result = _RETURN.match(line)
        if result:
            returned |= set(result.group(1).replace(" ", "").split(","))
    return [(name, rows, size) for ssa, name, rows, size in allocations if ssa not in returned]


def name_kernel_scope_buffers(buffers: list[HbmBuffer], kernel_scope: list[tuple[str, int, int]]) -> list[HbmBuffer]:
    """``buffers`` with ``nki_shared_scratch_N`` renamed to the kernel-scope allocation it holds.

    The scratch variables, by ``N``, must match ``kernel_scope`` one to one in rows and bytes;
    otherwise the buffers are returned unchanged (nothing is renamed).
    """
    scratch = sorted((int(m.group(1)), b) for b in buffers if (m := _SCRATCH.match(b.name)))
    if len(scratch) != len(kernel_scope) or any(
        b.size != size or b.rows != rows for (_, b), (_, rows, size) in zip(scratch, kernel_scope, strict=True)
    ):
        return buffers
    renamed = {id(b): name for (_, b), (name, _, _) in zip(scratch, kernel_scope, strict=True)}
    return [HbmBuffer(renamed[id(b)], b.space, b.start, b.size, b.rows) if id(b) in renamed else b for b in buffers]


def locate_write_only(write_only: list[str], buffers: list[HbmBuffer]) -> list[str]:
    """One line per write-only buffer: where it was placed and what it overlaps, or that it was not found."""
    lines = []
    for name in write_only:
        placed = [b for b in buffers if b.name == name]
        if not placed:
            lines.append(f"{name}: written and never read; not located in def.json")
        for a in placed:
            overlaps = [b for b in buffers if b is not a and b.space == a.space and a.start < b.end and b.start < a.end]
            shared = ", ".join(f"{b.name} [{b.start}, +{b.size})" for b in overlaps) or "nothing"
            lines.append(f"{name}: written and never read; at [{a.start}, +{a.size}), overlaps {shared}")
    return lines


def assert_no_write_only_buffers(artifact_dir: str) -> None:
    """Fail if the kernel compiled in ``artifact_dir`` has a shared-HBM buffer that is written and never read.

    ``artifact_dir`` is a test's output directory: ``file.neff`` and ``artifacts/module.mlir``.
    """
    with open(os.path.join(artifact_dir, "artifacts", "module.mlir")) as f:
        module_mlir = f.read()
    write_only = write_only_hbm_buffers(module_mlir)
    if not write_only:
        return
    kernel_scope = kernel_scope_hbm_allocations(module_mlir)
    problems = []
    for subgraph, buffers in sorted(read_neff_buffers(os.path.join(artifact_dir, "file.neff")).items()):
        problems += [
            f"{subgraph}: {line}"
            for line in locate_write_only(write_only, name_kernel_scope_buffers(buffers, kernel_scope))
        ]
    raise AssertionError("write-only HBM buffer gate failed for " + artifact_dir + ":\n  " + "\n  ".join(problems))
