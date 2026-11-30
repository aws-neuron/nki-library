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

"""NKI Library - Neuron Kernel Interface Library."""

import importlib
import importlib.machinery
import logging
import os
import pkgutil
import sys
import threading
from importlib.util import find_spec as _find_spec

_logger = logging.getLogger(__name__)

_SETUP_IN_PROGRESS = False
NKILIB_FORCE_BUNDLED_LIBRARY_ENV_VAR_KEY = "NKILIB_FORCE_BUNDLED_LIBRARY"

_BUNDLED_NAME = 'nkilib'
_STANDALONE_NAME = 'nkilib_src.nkilib'
# Marks the finder below with its version. The bundled and standalone copies of this file define
# distinct classes, and their versions can differ: the newer finder replaces the older one. Raise the
# version with each fix to the finder, so that a fixed copy replaces one without the fix.
_LATE_IMPORT_FINDER_MARKER = '_nkilib_late_import_finder_version'
_LATE_IMPORT_FINDER_VERSION = 3


def _swapped_standalone():
    """Return the standalone package when ``nkilib`` was swapped to it, otherwise None.

    Equal ``sys.modules`` entries are not enough: an alias that maps ``nkilib_src.nkilib`` onto the
    bundled ``nkilib`` makes them equal too, with no standalone package installed.
    """
    standalone = sys.modules.get(_STANDALONE_NAME)
    if standalone is None or sys.modules.get(_BUNDLED_NAME) is not standalone:
        return None
    if getattr(standalone, '__name__', None) != _STANDALONE_NAME:
        return None
    return standalone


def _standalone_name(name):
    """Return the ``nkilib_src.nkilib`` name of an ``nkilib`` name."""
    return _STANDALONE_NAME + name[len(_BUNDLED_NAME) :]


def _is_initializing(module):
    return bool(getattr(getattr(module, '__spec__', None), '_initializing', False))


def _alias_loaded_submodules(alias, standalone_name):
    """Register the alias of each loaded submodule of a standalone package, except one still initializing."""
    standalone_prefix = standalone_name + '.'
    alias_prefix = alias + '.'
    for name, submodule in list(sys.modules.items()):
        if name.startswith(standalone_prefix) and submodule is not None and not _is_initializing(submodule):
            sys.modules.setdefault(alias_prefix + name[len(standalone_prefix) :], submodule)


class _AliasOnLoad:
    """Loads a standalone submodule with its own loader, then registers its ``nkilib`` alias."""

    def __init__(self, loader, alias):
        self.loader = loader
        self.alias = alias

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        # Give the module its own loader back before its code runs.
        spec = module.__spec__
        if spec is not None and spec.loader is self:
            spec.loader = self.loader
        if getattr(module, '__loader__', None) is self:
            module.__loader__ = self.loader
        self.loader.exec_module(module)
        sys.modules.setdefault(self.alias, module)
        if hasattr(module, '__path__'):
            _alias_loaded_submodules(self.alias, module.__name__)


class _NamesPerThread(threading.local):
    """A set of module names for each thread."""

    def __init__(self):
        self.names: set[str] = set()


class _LateImportFinder:
    """After the swap, import each ``nkilib.X`` as the ``nkilib_src.nkilib.X`` module object.

    The swap aliases only the submodules loaded at that moment. Without this finder, a later
    ``import nkilib.X`` runs the standalone file again under a second name, and its classes and
    enums are no longer the ones that ``nkilib_src.nkilib.X`` defines.

    The first import of a submodule by a new name sets it as an attribute of its package. That would
    replace an object of the same name that the package binds itself, such as a kernel function named
    after its module. So every alias exists before anything imports it: the swap, a package's alias
    and a submodule loaded under an aliased package each register the aliases of what they load. An
    import that would still replace such an object is refused.
    """

    def __init__(self):
        # The standalone names that _standalone_spec is asking the other finders for.
        self._asking = _NamesPerThread()

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(_STANDALONE_NAME + '.'):
            return self._standalone_spec(fullname, path, target)
        if not fullname.startswith(_BUNDLED_NAME + '.') or _swapped_standalone() is None:
            # No swap happened, or the bundled library is forced: nkilib serves its own submodules.
            return None
        standalone_name = _standalone_name(fullname)
        if standalone_name in sys.modules:
            module = sys.modules[standalone_name]
            if module is None:
                # The standalone name is blocked on purpose. Block this name too, instead of loading a copy.
                raise ModuleNotFoundError(
                    f"import of {fullname} halted; None in sys.modules for {standalone_name}", name=fullname
                )
            return self._alias_spec(fullname, getattr(module, '__file__', None), getattr(module, '__path__', None))
        parent = fullname.rpartition('.')[0]
        if sys.modules.get(parent) is not sys.modules.get(_standalone_name(parent)):
            # The standalone parent was removed or replaced: an alias now would mix two module trees.
            return None
        standalone_spec = _find_spec(standalone_name)
        if standalone_spec is None:
            return None
        return self._alias_spec(fullname, standalone_spec.origin, standalone_spec.submodule_search_locations)

    def _alias_spec(self, fullname, origin, search_locations):
        spec = importlib.machinery.ModuleSpec(fullname, self, origin=origin, is_package=search_locations is not None)
        if search_locations is not None:
            spec.submodule_search_locations = list(search_locations)
        return spec

    def _standalone_spec(self, fullname, path, target):
        """Find a standalone submodule of an aliased package, with a loader that registers its alias.

        A submodule that loads after its package's alias exists is not in the package's sweep, so its
        alias is registered as soon as it has loaded, before the package can bind its name to anything.

        The spec comes from the other finders on sys.meta_path. One of them may in turn ask every
        finder on sys.meta_path, as coverage tools do, and so ask this one for the same name. This one
        then returns None and leaves the name to the others; otherwise the two would ask each other
        until the stack ran out.
        """
        if _swapped_standalone() is None:
            return None
        alias = _BUNDLED_NAME + fullname[len(_STANDALONE_NAME) :]
        package = sys.modules.get(fullname.rpartition('.')[0])
        if package is None or sys.modules.get(alias.rpartition('.')[0]) is not package or alias in sys.modules:
            return None
        asking = self._asking.names
        if fullname in asking:
            return None
        asking.add(fullname)
        try:
            for finder in sys.meta_path:
                if finder is self or getattr(finder, _LATE_IMPORT_FINDER_MARKER, None) is not None:
                    continue
                find_spec = getattr(finder, 'find_spec', None)
                spec = find_spec(fullname, path, target) if find_spec is not None else None
                if spec is not None:
                    break
            else:
                return None
        finally:
            asking.discard(fullname)
        if spec.loader is not None and hasattr(spec.loader, 'exec_module'):
            spec.loader = _AliasOnLoad(spec.loader, alias)
        return spec

    def create_module(self, spec):
        standalone_name = _standalone_name(spec.name)
        module = importlib.import_module(standalone_name)
        if _is_initializing(module):
            # Only a circular import through both names gets here. An alias of a module that is
            # still initializing would outlive a failure of that initialization, so refuse it.
            raise ImportError(
                f"cannot import {spec.name} while {standalone_name} is initializing; import {standalone_name}",
                name=spec.name,
            )
        # The import system replaces __spec__ with this alias spec next; exec_module restores it.
        spec.loader_state = module.__spec__
        return module

    def exec_module(self, module):
        spec = module.__spec__
        if spec is None or spec.loader is not self:
            return
        module.__spec__ = spec.loader_state
        package_name, _, child = spec.name.rpartition('.')
        bound = getattr(sys.modules.get(package_name), child, module)
        if bound is not module:
            # The import system would set the package's attribute to this module after this returns.
            raise ImportError(
                f"importing {spec.name} would replace {package_name}.{child}, which is bound to {bound!r}; "
                f"import {_standalone_name(spec.name)} instead",
                name=spec.name,
            )
        if spec.submodule_search_locations is not None:
            # Alias the submodules that the package loaded while it initialized.
            _alias_loaded_submodules(spec.name, _standalone_name(spec.name))

    # runpy (python -m) and inspection tools call these on a spec found before the module is imported.
    def _standalone_loader(self, fullname):
        standalone_name = _standalone_name(fullname)
        module = sys.modules.get(standalone_name)
        spec = getattr(module, '__spec__', None) if module is not None else _find_spec(standalone_name)
        if spec is None or spec.loader is None:
            raise ImportError(f"no loader for {standalone_name}", name=fullname)
        return spec.loader, standalone_name

    def get_code(self, fullname):
        loader, standalone_name = self._standalone_loader(fullname)
        return loader.get_code(standalone_name)

    def get_source(self, fullname):
        loader, standalone_name = self._standalone_loader(fullname)
        return loader.get_source(standalone_name)

    def is_package(self, fullname):
        loader, standalone_name = self._standalone_loader(fullname)
        return loader.is_package(standalone_name)


def _install_late_import_finder() -> None:
    """Put the late-import finder first on sys.meta_path, unless an equal or newer one is there."""
    installed = [finder for finder in sys.meta_path if getattr(finder, _LATE_IMPORT_FINDER_MARKER, None) is not None]
    if any(getattr(finder, _LATE_IMPORT_FINDER_MARKER) >= _LATE_IMPORT_FINDER_VERSION for finder in installed):
        return
    for finder in installed:
        sys.meta_path.remove(finder)
    finder = _LateImportFinder()
    setattr(finder, _LATE_IMPORT_FINDER_MARKER, _LATE_IMPORT_FINDER_VERSION)
    sys.meta_path.insert(0, finder)


def _is_force_bundled() -> bool:
    """Check if NKILIB_FORCE_BUNDLED_LIBRARY env var is set to true."""
    val = os.environ.get(NKILIB_FORCE_BUNDLED_LIBRARY_ENV_VAR_KEY, '').lower()
    result = val in ('1', 'true', 'yes', 'on')
    _logger.debug(f"{NKILIB_FORCE_BUNDLED_LIBRARY_ENV_VAR_KEY}=%r, forcing bundled: %s", val, result)
    return result


def _is_bundled_context() -> bool:
    """Return True if running as bundled nkilib in neuronx-cc."""
    return __name__ == 'nkilib'


def _is_standalone_available() -> bool:
    try:
        return _find_spec('nkilib_src.nkilib') is not None
    except:
        return False


def _try_setup_src_nkilib() -> bool:
    """Attempt to use standalone nkilib, return True if successful.
    Returns False if we were not able to discover nkilib standalone.

    Raises:
        ImportError: If standalone nkilib is found but fails to import.
            This ensures users are aware of configuration issues rather than
            silently falling back to bundled implementation.
    """
    global _SETUP_IN_PROGRESS

    # Check if user explicitly wants bundled library
    if _is_force_bundled():
        _logger.debug("Returning False - NKILIB_FORCE_BUNDLED_LIBRARY is set, forcing bundled nkilib")
        return False

    # Guard: prevent re-entry during circular imports
    if _SETUP_IN_PROGRESS:
        _logger.debug("Returning False - setup already in progress (bundled nkilib)")
        return False

    # Context check: only do override in bundled context
    if not _is_bundled_context():
        _logger.debug("Returning False - not in bundled context (global nkilib)")
        return False

    # Guard: already swapped
    current = sys.modules.get(__name__)
    if current is not None and getattr(current, '__name__', '') == 'nkilib_src.nkilib':
        lib_path = getattr(current, '__file__', 'unknown')
        _logger.debug("Returning True - already swapped to global nkilib at %s", lib_path)
        return True

    # Check if standalone nkilib module specifically is discoverable
    if not _is_standalone_available():
        _logger.debug("Returning False - standalone nkilib not found (using bundled nkilib)")
        return False

    _SETUP_IN_PROGRESS = True
    try:
        # Double-check availability before import (validates deps, syntax, etc.)
        import nkilib_src.nkilib as _impl

        if getattr(_impl, '__name__', None) != 'nkilib_src.nkilib':
            # An alias resolved nkilib_src.nkilib to this bundled module: there is no standalone to swap to.
            _logger.debug("Returning False - nkilib_src.nkilib is an alias of %r (using bundled nkilib)", _impl)
            return False

        # Replace this module
        sys.modules[__name__] = _impl

        # Alias all submodules
        for key in list(sys.modules.keys()):
            if key.startswith('nkilib_src.nkilib.'):
                alias = key.replace('nkilib_src.nkilib.', 'nkilib.')
                sys.modules[alias] = sys.modules[key]
        # Submodules imported after the swap share their module objects the same way.
        _install_late_import_finder()

        standalone_path = getattr(_impl, '__file__', 'unknown')
        _logger.debug("Returning True - successfully swapped to global nkilib at %s", standalone_path)
        return True
    except Exception as e:
        # Standalone was found but failed to import - fail with clear error
        # instead of silently falling back to bundled implementation
        raise ImportError(
            f"nkilib_src package was found but failed to import: {e}\n\n"
            "This typically happens when nkilib_src has missing dependencies "
            "or is incorrectly installed.\n\n"
            "To fix this issue, either:\n"
            "  1. Install the missing dependencies for nkilib_src\n"
            "  2. Uninstall nkilib_src if you want to use the bundled version: "
            "pip uninstall nki-library"
        ) from e
    finally:
        _SETUP_IN_PROGRESS = False


if __name__ == _STANDALONE_NAME:
    # Also installed from the standalone copy, so that it works with a compiler whose bundled copy
    # of this file predates it. It stays inactive until a swap happens.
    _install_late_import_finder()

if not _try_setup_src_nkilib():
    # was not able to setup standalone nkilib, import the bundled one instead
    # dynamically discover all submodules of the bundled nkilib
    for _importer, _modname, _ispkg in pkgutil.iter_modules(__path__):
        _ = importlib.import_module(f'.{_modname}', __name__)
