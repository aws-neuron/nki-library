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
"""Robust cache-invalidation key for torch-ref output caching.

The torch-ref golden cache must invalidate whenever the reference computation
changes — including edits to *helper* functions the reference calls transitively
(e.g. mx_matmul, quantize_to_mx), not just the top-level function body. A naive
``inspect.getsource(ref_fn)`` misses helper edits and would silently serve a
stale golden, masking real kernel bugs.

This module computes a ``dep_hash`` over the full source of every in-package
module the reference transitively imports, discovered by a static AST import
walk starting from the modules that define the reference's code. They come
from the functions' own code, not from the __module__ functools.wraps copies
onto a wrapper (see _reference_code). Any edit to any reached module changes
the hash. It deliberately over-invalidates (an unrelated
edit in a shared module busts the cache) — over-invalidation costs a recompute,
never a wrong golden.

Third-party dependencies whose math affects the golden (the neuron_dtypes C
extensions that pack/unpack MX x4, plus ml_dtypes/numpy/torch/scipy/nki) are NOT
reached by the source walk — they are captured separately by
``dependency_version_hash`` (C-extension .so bytes + library version strings),
which the cache encodes in the S3 path, the way the NEFF cache encodes
``neuronxcc.__version__`` in its own. The compiler is deliberately NOT part of
that fingerprint (point 5 below), so a golden stays cached across compiler builds.

REFERENCE PURITY CONTRACT
-------------------------
The cache is only correct if a cached reference is a *pure function of*::

    (kwargs, in-package source under _PKG_PREFIXES, pinned third-party deps)

Equivalently: given the same kwargs, the reference must return the same golden
across runs, with every input that affects the result flowing through one of the
three hashed surfaces. The following are OUTSIDE the hashes and therefore MUST
NOT influence a cached reference's output — any of them silently serves a stale
golden (the worst failure for a validation cache, since a broken kernel passes):

  1. First-party source outside _PKG_PREFIXES. The AST walk only follows imports
     whose top-level package is in _PKG_PREFIXES = ("nkilib_src", "nkilib",
     "test"). A reference importing numeric helpers from any OTHER first-party
     top-level package would not invalidate on edits there. If a reference's
     transitive import graph ever grows such a dependency, add its prefix here.
  2. Dynamic imports of FIRST-PARTY modules (importlib.import_module(name) /
     __import__(name) with a non-literal or out-of-prefix name) are invisible to
     the static walk. (Function-local `from ... import x` literals ARE caught —
     ast.walk descends into function bodies. Third-party dynamic imports such as
     __import__('ml_dtypes') are fine: their numerics are pinned by
     dependency_version_hash.)
  3. External data files read at runtime (lookup tables, .bin/.npy/config). Their
     contents are in no hash; edits change nothing. References MUST NOT read
     external data files.
  4. Impurity: unseeded RNG, env vars, wall-clock, or any global mutable state
     that affects numerics. A reference must be deterministic in its kwargs.
  5. The compiler (neuronxcc, including the legacy neuronxcc.nki namespace). Each
     compiler build has a new version, and keying on it started the cache over
     with every build, so the version hash leaves it out (see _VERSION_LIBS). A
     reference MUST NOT import or use anything from neuronxcc. The purity scan
     declines one whose numeric source imports it; test modules are not scanned
     (see _NUMERIC_SOURCE_PREFIXES), so a test-module reference that used it could
     serve a golden computed under another compiler build.

When adding a new cached reference, re-confirm the five points above hold for its
full transitive call graph.
"""

import ast
import functools
import hashlib
import importlib
import inspect
import logging
import os
import sys
import textwrap
import types
from typing import Any, Callable

log = logging.getLogger(__name__)

# Package prefixes whose modules are treated as "ours" and hashed. Everything
# else (third-party) is considered stable / version-pinned and skipped.
_PKG_PREFIXES = ("nkilib_src", "nkilib", "test")

# Third-party libraries whose version/build affects golden numerics but are NOT
# reached by the in-package source walk. Captured by the version hash
# (dependency_version_hash), which the cache encodes in the S3 path so a bump
# re-namespaces the cache. ml_dtypes underlies the MX x4 dtypes; numpy/torch/scipy
# do reference math; nki the custom fp8 dtypes (its wheel also ships neuron_dtypes,
# pinned by its .so bytes). neuronxcc is deliberately absent (purity contract point
# 5): no reference uses the compiler, and each compiler build has a new version.
# As it is absent from _PINNED_TOP_LEVEL too, the purity scan declines a reference
# whose numeric source imports it, instead of serving a golden of another build.
_VERSION_LIBS = ("ml_dtypes", "numpy", "torch", "scipy", "nki")

# Third-party top-level packages a reference may import and still be cacheable,
# because their numerics are pinned. Derived from _VERSION_LIBS plus neuron_dtypes
# (pinned by its C-extension .so bytes, not a version string), so the purity
# allowlist can never drift out of sync with what the version hash actually pins.
_PINNED_TOP_LEVEL = frozenset(_VERSION_LIBS) | {"neuron_dtypes"}

# Callables whose use makes a reference impure w.r.t. the cache key — either a
# file read (contents in no hash) or a dynamic import (target unresolvable, so its
# source can't be hashed). A reference reaching any of these is declined for
# caching (fail-closed to recompute), never served a possibly-stale golden.
# Matched on the call's attribute/name tail, so aliased module objects (np.load,
# numpy.load, ...) are all caught. Point 4 of the purity contract (RNG / env /
# clock / global state) is NOT covered here — deferred to a separate check.
_IMPURE_FILE_READ_CALLS = frozenset({"load", "fromfile", "loadtxt", "genfromtxt", "memmap"})
_IMPURE_DYNAMIC_IMPORT_CALLS = frozenset({"import_module", "__import__"})


def _module_file(module_name: str) -> str | None:
    """Resolve an imported module name to its .py file path, using sys.modules
    when available (handles installed-package layout) and falling back to None."""
    mod = sys.modules.get(module_name)
    if mod is not None:
        f = getattr(mod, "__file__", None)
        if f and f.endswith(".py") and os.path.exists(f):
            return f
    return None


def _resolve_relative(base_module: str, node: ast.ImportFrom, is_package: bool = False) -> str | None:
    """Resolve a ``from . import x`` / ``from ..y import z`` to an absolute module.

    Level 1 is the package that holds base_module, or base_module itself when it is a package
    (its ``__init__.py``).
    """
    if node.level == 0:
        return node.module
    parts = base_module.split(".")
    if is_package:
        parts.append("__init__")
    base = parts[: -node.level] if node.level <= len(parts) else []
    return ".".join(base + ([node.module] if node.module else []))


def _in_pkg(module_name: str) -> bool:
    return any(module_name == p or module_name.startswith(p + ".") for p in _PKG_PREFIXES)


def _is_kernel_library_name(module_name: str) -> bool:
    return any(module_name == p or module_name.startswith(p + ".") for p in ("nkilib", "nkilib_src"))


def _swapped_to_this_package() -> bool:
    """Whether nkilib is this package's nkilib_src.nkilib, as the compiler's copy of nkilib arranges.

    Equal sys.modules entries alone are not enough: an alias that maps nkilib_src.nkilib onto the
    compiler-bundled nkilib makes them equal too.
    """
    standalone = sys.modules.get("nkilib_src.nkilib")
    return (
        standalone is not None
        and sys.modules.get("nkilib") is standalone
        and getattr(standalone, "__name__", None) == "nkilib_src.nkilib"
    )


def _canonical_module_name(module_name: str) -> str:
    """Return the name a kernel library module runs under, so a key names each module once.

    A loaded module is named by its __name__. When this package is installed, each nkilib.X is
    the module that runs as nkilib_src.nkilib.X, and the modules X imports relatively load only
    under that name, so walking from it reaches them and the key does not depend on which name a
    test used. With only the compiler-bundled library, nkilib.X is its own module.
    """
    if not _is_kernel_library_name(module_name):
        return module_name
    loaded_name = getattr(sys.modules.get(module_name), "__name__", None)
    if isinstance(loaded_name, str):
        return loaded_name
    if (module_name == "nkilib" or module_name.startswith("nkilib.")) and _swapped_to_this_package():
        return "nkilib_src." + module_name
    return module_name


def _transitive_module_files(root_module: str) -> dict[str, str]:
    """Return {module_name: file_path} for root_module plus every in-package
    module it transitively imports (resolved via static AST + sys.modules)."""
    seen: set[str] = set()
    stack = [root_module]
    files: dict[str, str] = {}
    while stack:
        mod = _canonical_module_name(stack.pop())
        if mod in seen:
            continue
        seen.add(mod)
        path = _module_file(mod)
        if not path:
            continue
        files[mod] = path
        is_package = os.path.basename(path) == "__init__.py"
        try:
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read())
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                target = _resolve_relative(mod, node, is_package)
                if target and _in_pkg(target):
                    stack.append(target)
                    # also enqueue submodule targets imported by name
                    for alias in node.names:
                        stack.append(f"{target}.{alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if _in_pkg(alias.name):
                        stack.append(alias.name)
    return files


def _top_level(module_name: str) -> str:
    return module_name.split(".", 1)[0]


# Prefixes holding the golden computation. The purity scan runs only on these; the
# remaining in-package prefix "test" is scaffolding whose framework imports/file-reads
# never compute the golden. Test-module source is still hashed (edits invalidate);
# only the scan is scoped.
_NUMERIC_SOURCE_PREFIXES = ("nkilib_src", "nkilib")


def _is_numeric_source(module_name: str) -> bool:
    return any(module_name == p or module_name.startswith(p + ".") for p in _NUMERIC_SOURCE_PREFIXES)


def _purity_violation(files: dict[str, str]) -> str | None:
    """Statically scan the transitive in-package sources for a cache-purity
    violation the key can't otherwise capture. Returns a human-readable reason if
    the reference is unsafe to cache, else None. Covers points 1-3 of the purity
    contract; point 4 (RNG / env / clock / global state) is out of scope here.

      1. An import of a top-level package that is neither in-package (hashed) nor a
         version-pinned dep (namespaced by the version hash) nor stdlib — its
         source/version is in no key, so an edit there could serve a stale golden.
         neuronxcc is one (see _VERSION_LIBS).
      2. A dynamic import (importlib.import_module / __import__) — target
         unresolvable, so its source can't be hashed.
      3. A file read (open / np.load / np.fromfile / ...) — file contents are in no
         key, so a changed file serves a stale golden.

    Scanned only on numeric-source modules (see _NUMERIC_SOURCE_PREFIXES).

    Detection is static: aliased/reflective forms (getattr, pre-bound aliases) can
    evade it, matching the reflective-call gap the contract already documents.
    """
    for mod in sorted(files):
        if not _is_numeric_source(mod):
            continue
        try:
            with open(files[mod], encoding="utf-8") as f:
                tree = ast.parse(f.read())
        except (OSError, SyntaxError):
            # Unreadable/unparseable source is handled as uncacheable by
            # dependency_hash (returns None); nothing to scan here.
            continue
        for node in ast.walk(tree):
            # (1) out-of-allowlist imports
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = _top_level(alias.name)
                    if not (_in_pkg(alias.name) or top in _PINNED_TOP_LEVEL or top in sys.stdlib_module_names):
                        return f"{mod}: imports unpinned package {top!r} (not in-package, version-pinned, or stdlib)"
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:  # absolute import
                    top = _top_level(node.module)
                    if not (_in_pkg(node.module) or top in _PINNED_TOP_LEVEL or top in sys.stdlib_module_names):
                        return f"{mod}: imports unpinned package {top!r} (not in-package, version-pinned, or stdlib)"
            # (2) dynamic imports, (3) file reads — matched on the call's tail name
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute):
                    name = fn.attr
                elif isinstance(fn, ast.Name):
                    name = fn.id
                else:
                    continue
                if name in _IMPURE_DYNAMIC_IMPORT_CALLS:
                    return f"{mod}: uses dynamic import {name!r} (target unhashable)"
                if name == "open" or name in _IMPURE_FILE_READ_CALLS:
                    return f"{mod}: reads a file via {name!r} (contents in no cache key)"
    return None


@functools.lru_cache(maxsize=128)
def dependency_hash(*root_modules: str) -> str | None:
    """SHA-256 over the full source of every in-package module transitively
    imported from the root modules (a reference's code can span several, see
    _reference_code). Returns a 16-hex-char digest, or None if the reference is
    unsafe to cache: a root's source wasn't found, any reached module's source
    can't be read (a placeholder there would freeze the hash and stop tracking
    edits), or a static purity scan finds an out-of-allowlist import, a dynamic
    import, or a file read (see _purity_violation). Cached per set of roots
    (module set is stable within a process)."""
    if not root_modules:
        return None
    files: dict[str, str] = {}
    for root_module in root_modules:
        reached = _transitive_module_files(root_module)
        if _canonical_module_name(root_module) not in reached:
            # Hashing the rest without the root would serve the golden after an edit to the root.
            log.debug("torch-ref cache: declining to cache — the source of %s was not found", root_module)
            return None
        files.update(reached)
    violation = _purity_violation(files)
    if violation is not None:
        log.debug("torch-ref cache: declining to cache — %s", violation)
        return None
    h = hashlib.sha256()
    for mod in sorted(files):
        try:
            with open(files[mod], "rb") as f:
                src = f.read()
        except OSError:
            # A reached module's source is unreadable: no content-tracking hash possible.
            return None
        h.update(mod.encode())
        h.update(b"\x00")
        h.update(hashlib.sha256(src).digest())
    return h.hexdigest()[:16]


# The qualified name of torch_ref_wrapper's numpy<->torch adapter (in either copy of the library).
_TORCH_REF_ADAPTER_QUALNAME = "torch_ref_wrapper.<locals>.wrapped"


def _is_torch_ref_adapter(fn: object) -> bool:
    """Whether fn is torch_ref_wrapper's adapter, which only converts the kwargs and calls the
    reference it wraps. It is recognized by its code: functools.wraps copies the
    _torch_ref_cache_options the adapter publishes onto any function that wraps it."""
    code = getattr(fn, "__code__", None)
    return isinstance(code, types.CodeType) and code.co_qualname == _TORCH_REF_ADAPTER_QUALNAME


def _reference_code(torch_ref_fn: Callable) -> tuple[list[types.FunctionType], list[functools.partial]]:
    """Return the functions whose code a reference runs, outermost first, and the partials that
    bind their arguments.

    functools.wraps copies __module__ and __qualname__ from the object it wraps, so a reference
    can carry another module's name. A test's wrapper decorated with functools.wraps(<@nki.jit
    kernel>), to take the kernel's signature, reports the kernel's nki.framework.kernel, and
    torch_ref_wrapper over a functools.partial reports functools. A wrapper of another function
    reports that function's module, though its own code runs too. So follow the reference down
    __wrapped__, a partial to its func and a bound method to its function, and collect every
    function on the way except torch_ref_wrapper's adapter: a function's __code__ and __globals__
    are its own, whatever wraps copied. Stop at an object that isn't Python code, such as the
    kernel above, which only lends its signature. The list is empty when the reference reaches
    no Python function, such as a builtin or a callable object; callers then fall back to
    __module__.
    """
    functions: list[types.FunctionType] = []
    partials: list[functools.partial] = []
    current: object = torch_ref_fn
    for _ in range(64):  # bounds a __wrapped__ cycle
        if isinstance(current, functools.partial):
            partials.append(current)
            current = current.func
        elif isinstance(current, types.MethodType):
            current = current.__func__
        elif isinstance(current, types.FunctionType):
            if not _is_torch_ref_adapter(current):
                functions.append(current)
            current = getattr(current, "__wrapped__", None)
        else:
            break
    return functions, partials


def _reference_modules(torch_ref_fn: Callable) -> tuple[str, ...]:
    """The modules that define the reference's code (see _reference_code), outermost first, else
    its __module__."""
    functions, _ = _reference_code(torch_ref_fn)
    names: list[str] = []
    for function in functions:
        name = function.__globals__.get("__name__")
        if isinstance(name, str) and name not in names:
            names.append(name)
    if names:
        return tuple(names)
    fallback = getattr(torch_ref_fn, "__module__", None)
    return (fallback,) if isinstance(fallback, str) else ()


def _callable_name(obj: Any) -> str:
    """A callable's defining module and qualified name, from its code when it has any."""
    code = getattr(obj, "__code__", None)
    module = (getattr(obj, "__globals__", None) or {}).get("__name__") or getattr(obj, "__module__", None)
    qualname = code.co_qualname if code is not None else getattr(obj, "__qualname__", type(obj).__qualname__)
    return f"{module}.{qualname}"


def ref_qualname(torch_ref_fn: Callable) -> str:
    """The reference's qualified name for the cache key: the __qualname__ of the outermost function
    of its code (see _reference_code), so a functools.partial is named after its function rather
    than the adapter around it; else its own __qualname__."""
    functions, _ = _reference_code(torch_ref_fn)
    if functions:
        return functions[0].__qualname__
    return getattr(torch_ref_fn, "__qualname__", "torch_ref")


def ref_partial_bindings(torch_ref_fn: Callable) -> list[dict[str, Any]]:
    """The arguments that each functools.partial on the way to the reference's code binds, with
    the callable it binds them to (see _reference_code). They change the golden but are not in
    its kwargs, so the cache folds them into its key; empty when the reference has no partial."""
    _, partials = _reference_code(torch_ref_fn)
    return [{"func": _callable_name(p.func), "args": p.args, "keywords": dict(p.keywords)} for p in partials]


def _side_effect_writes(torch_ref_fn: Callable) -> list[str]:
    """Return the distinct captured variables a reference writes into by subscript — the
    comparator-visible side effect that makes it unsafe to cache. Empty list means none
    were found (the reference looks cacheable).

    A reference is only safe to cache if its result flows entirely through the returned
    golden dict. Some test refs instead stash a value in a closure ``holder`` dict as a
    side effect of running, which a comparator reads back. The cache serves the golden on
    a HIT without invoking the reference, so the stash never fires and the comparator
    raises KeyError. Declining to cache such a reference (recompute every run) keeps the
    stash firing — the fail-closed choice, matching mark_uncacheable's manual opt-out.

    Detection is static and parses each function of the reference's code (see
    _reference_code). It targets the subscript-store form (``holder[k] = v``) because
    that is how every stash in this codebase is written; other mutation forms
    (holder.append(...), an aliased or helper-driven write) can evade it, so
    mark_uncacheable remains the explicit override. A miss here only reverts to needing
    that decorator, never serves a stale golden.
    """
    # Any function of the reference's own code can hold a stash: not torch_ref_wrapper's
    # numpy<->torch adapter, nor a kernel that only lends its signature.
    functions, _ = _reference_code(torch_ref_fn)
    captured: list[str] = []
    for fn in functions:
        for name in _captured_subscript_writes(fn):
            if name not in captured:
                captured.append(name)
    return captured


def _captured_subscript_writes(fn: types.FunctionType) -> list[str]:
    """The captured variables one function writes into by subscript (see _side_effect_writes)."""
    try:
        # dedent because these refs are nested in test methods -> getsource returns indented text
        # that ast.parse would reject.
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return []  # sourceless (builtin / __main__): dependency hashing already declines it
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    # The first function definition in the parsed source is the reference itself.
    func = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if func is None:
        return []

    # Phase 1: collect the names bound LOCALLY in the function. Writing a local can't leak to a
    # comparator, so it is safe; only a write to a name NOT in this set is a captured (free)
    # variable — the dangerous case. Locals are the parameters plus everything the body binds.
    local_names: set[str] = {a.arg for a in [*func.args.args, *func.args.kwonlyargs, *func.args.posonlyargs]}
    if func.args.vararg:
        local_names.add(func.args.vararg.arg)
    if func.args.kwarg:
        local_names.add(func.args.kwarg.arg)
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            local_names.update(t.id for t in node.targets if isinstance(t, ast.Name))  # x = ...
            for t in node.targets:
                if isinstance(t, (ast.Tuple, ast.List)):
                    local_names.update(e.id for e in t.elts if isinstance(e, ast.Name))  # a, b = ...
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            local_names.add(node.target.id)  # x: T = ...
        elif isinstance(node, (ast.For, ast.AsyncFor)) and isinstance(node.target, ast.Name):
            local_names.add(node.target.id)  # for x in ...

    # Phase 2: find subscript stores (holder[k] = v / holder[k] += v) whose base is a captured
    # variable — the stash pattern. Collect the distinct captured names written (deduped).
    captured: list[str] = []
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            targets = [t for t in node.targets if isinstance(t, ast.Subscript)]  # a[i] = b[j] = v -> both
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
            targets = [node.target]
        else:
            continue
        for target in targets:
            # target.value is the object being indexed (the `holder` in holder[k]); flag it when
            # it is a bare captured name (not a local, not already recorded).
            if (
                isinstance(target.value, ast.Name)
                and target.value.id not in local_names
                and target.value.id not in captured
            ):
                captured.append(target.value.id)
    return captured


def ref_dependency_hash(torch_ref_fn: Callable) -> str | None:
    """Dependency hash for a torch_ref function, over the full transitive in-package import
    graphs of the modules that define its code (see _reference_code), which can differ from
    the __module__ functools.wraps copied. Returns None (uncacheable -> recompute) when the
    reference is unsafe to cache: a module can't be resolved to a .py file, its transitive
    source fails the purity scan, or it has a comparator-visible side effect (see
    _side_effect_writes).

    Without the module the transitive import graph is invisible, so a body-only
    hash would miss edits to helper functions the reference calls and skip the
    purity scan (points 1-3) — either could serve a stale golden. Declining is
    fail-closed and preserves the "never a wrong hit" invariant; an unresolvable
    module is a rare edge case (a builtin, or a ref defined in __main__).
    """
    side_effects = _side_effect_writes(torch_ref_fn)
    if side_effects:
        captured = ", ".join(repr(name) for name in side_effects)
        log.debug("torch-ref cache: declining to cache — writes captured %s by subscript", captured)
        return None
    roots = _reference_modules(torch_ref_fn)
    if roots and all(_module_file(root) for root in roots):
        # dependency_hash also runs the purity scan (points 1-3) and returns None
        # if the reference is unsafe to cache.
        return dependency_hash(*roots)
    log.debug(
        "torch-ref cache: module for %r unresolvable; declining to cache (fail-closed)",
        getattr(torch_ref_fn, "__qualname__", torch_ref_fn),
    )
    return None


def _neuron_dtypes_so_paths() -> list[str]:
    """Locate the neuron_dtypes compiled extensions (the MX x4 pack/unpack code).

    neuron_dtypes has no __version__, so we fingerprint its C-extension bytes
    directly: a rebuild that changes packing behavior changes the .so bytes."""
    try:
        mod = importlib.import_module("neuron_dtypes")
    except Exception:
        return []
    pkg_file = getattr(mod, "__file__", None)
    if not pkg_file:
        return []
    impl_dir = os.path.join(os.path.dirname(pkg_file), "_impl")
    try:
        # listdir straight away (no isdir pre-check) — avoids a TOCTOU window and
        # returns [] uniformly if the dir is missing or unreadable.
        return sorted(os.path.join(impl_dir, f) for f in os.listdir(impl_dir) if f.endswith(".so"))
    except OSError:
        return []


@functools.lru_cache(maxsize=1)
def dependency_version_hash() -> str:
    """Fingerprint the environment whose change would alter golden numerics:
    the Python interpreter minor version, the neuron_dtypes C-extension .so bytes,
    plus ml_dtypes/numpy/torch/scipy/nki versions. Not the neuronxcc version: no
    reference uses the compiler (see _VERSION_LIBS).

    Encoded by the cache in the S3 path so any dependency bump or C-extension
    rebuild produces a fresh namespace (a clean miss, never a stale golden).
    Process-cached. Returns a 12-hex-char digest."""
    h = hashlib.sha256()
    # Python interpreter minor version: hash()/set-dict ordering and RNG-adjacent
    # semantics can shift across interpreter versions, so a Python upgrade must
    # re-namespace the cache rather than risk serving a golden computed under
    # different semantics. Over-invalidates (most bumps don't change numerics) —
    # but over-invalidation only costs a recompute, never a wrong golden.
    h.update(f"python={sys.version_info[0]}.{sys.version_info[1]}\x00".encode())
    # C-extension bytes (neuron_dtypes has no version string)
    for so in _neuron_dtypes_so_paths():
        h.update(os.path.basename(so).encode())
        h.update(b"\x00")
        try:
            with open(so, "rb") as f:
                h.update(hashlib.sha256(f.read()).digest())
        except OSError:
            h.update(b"<unreadable>")
    # library version strings
    for name in _VERSION_LIBS:
        try:
            ver = getattr(importlib.import_module(name), "__version__", "<none>")
        except Exception:
            ver = "<missing>"
        h.update(name.encode())
        h.update(b"=")
        h.update(str(ver).encode())
        h.update(b"\x00")
    return h.hexdigest()[:12]
