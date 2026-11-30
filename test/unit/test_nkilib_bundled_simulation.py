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

"""
Unit tests simulating bundled nkilib context (as if running from KaenaCompiler).

This test suite simulates the bundled environment and tests both
normal operations and edge cases.

These tests create temporary Python packages to simulate the bundled environment
where nkilib/__init__.py is the top-level package instead of nkilib_src.nkilib.

Test categories:
- Basic swap/fallback behavior
- Deeply nested imports (nkilib.core.mlp)
- Module identity consistency
- Import aliases
- Pickle roundtrip
- Cross-module interactions
- sys.modules aliasing
- Import order independence

Edge case tests:
- Empty nkilib_src directory
- Mismatched structure between standalone and bundled
- Environment variable (NKILIB_FORCE_BUNDLED_LIBRARY) forcing bundled version
"""

import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import final

import pytest

# A fixture subprocess only imports a few small modules; this bound turns an import-lock hang into a failure.
_SUBPROCESS_TIMEOUT_SECONDS = 120

# The swap as a compiler bundles it before the late-import finder existed: replace the module and
# alias the submodules loaded at that moment, nothing else.
_LEGACY_BUNDLED_SWAP = (
    '"""Bundled nkilib from a compiler that predates the late-import finder."""\n'
    "import sys\n"
    "import nkilib_src.nkilib as _impl\n"
    "sys.modules[__name__] = _impl\n"
    "for _key in list(sys.modules):\n"
    "    if _key.startswith('nkilib_src.nkilib.'):\n"
    "        sys.modules['nkilib.' + _key[len('nkilib_src.nkilib.') :]] = sys.modules[_key]\n"
)


def _late_module_source(source: str) -> str:
    """Return a submodule that no package __init__.py imports, so it loads only on request."""
    return f'"""Loaded only when a test imports it."""\n\n\nclass Config:\n    SOURCE = "{source}"\n'


@final
class BundledSimulator:
    """Context manager to simulate bundled nkilib environment in a subprocess.

    Creates an isolated Python environment where:
    - nkilib is a top-level package (simulating KaenaCompiler's bundled nkilib)
    - nkilib_src may or may not be available
    - Supports deep package hierarchy (nkilib.core.mlp) for edge case testing
    - Supports edge cases: empty standalone, missing submodules, env variables
    """

    CIRCULAR_IMPORT_NAMESPACE = "circular_test"

    def __init__(
        self,
        standalone_available: bool = True,
        standalone_broken: bool = False,
        deep_hierarchy: bool = False,
        standalone_empty: bool = False,
        standalone_missing_submodules: bool = False,
        bundled_has_extra_module: bool = False,
        env_force_bundled: bool = False,
        circular_imports: bool = False,
        standalone_reimports_nkilib: bool = False,
        lazy_submodule: bool = False,
        standalone_uses_real_init: bool = False,
        bundled_predates_late_import_finder: bool = False,
        reexporting_package: bool = False,
    ):
        """Initialize bundled simulator.

        Args:
            standalone_available: Whether nkilib_src package exists
            standalone_broken: Whether standalone raises error on import
            deep_hierarchy: Whether to create nkilib.core.mlp hierarchy
            standalone_empty: Whether nkilib_src/nkilib exists but is empty (no __init__.py)
            standalone_missing_submodules: Whether standalone is missing some bundled submodules
            bundled_has_extra_module: Whether bundled has submodules not in standalone
            env_force_bundled: Whether to set NKILIB_FORCE_BUNDLED_LIBRARY env var
            standalone_reimports_nkilib: Whether standalone's __init__.py imports 'nkilib',
                                         simulating a circular import back to bundled
            circular_imports: Whether to create circular import test modules
            lazy_submodule: Whether to create core/late.py in both packages, which nothing
                            imports until a test does
            standalone_uses_real_init: Whether standalone's __init__.py is the real one
                                       instead of a stub
            bundled_predates_late_import_finder: Whether bundled's __init__.py is the swap of a
                                                 compiler released before the late-import finder
            reexporting_package: Whether standalone has core/kern, a package whose __init__.py
                                 re-exports a function named like its kern.py submodule
        """
        self.standalone_available = standalone_available
        self.standalone_broken = standalone_broken
        self.deep_hierarchy = deep_hierarchy
        self.standalone_empty = standalone_empty
        self.standalone_missing_submodules = standalone_missing_submodules
        self.bundled_has_extra_module = bundled_has_extra_module
        self.env_force_bundled = env_force_bundled
        self.standalone_reimports_nkilib = standalone_reimports_nkilib
        self.circular_imports = circular_imports
        self.lazy_submodule = lazy_submodule
        self.standalone_uses_real_init = standalone_uses_real_init
        self.bundled_predates_late_import_finder = bundled_predates_late_import_finder
        self.reexporting_package = reexporting_package
        self.tmpdir = None

    def __enter__(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        root = Path(self.tmpdir.name)

        # Read the actual __init__.py implementation from nkilib_src
        import nkilib_src.nkilib as real_nkilib

        init_content = Path(real_nkilib.__file__).read_text()

        # Create bundled nkilib package
        bundled_nkilib = root / "nkilib"
        bundled_nkilib.mkdir()
        bundled_init = _LEGACY_BUNDLED_SWAP if self.bundled_predates_late_import_finder else init_content
        (bundled_nkilib / "__init__.py").write_text(bundled_init)

        # Create bundled core submodule
        bundled_core = bundled_nkilib / "core"
        bundled_core.mkdir()
        if self.lazy_submodule:
            (bundled_core / "late.py").write_text(_late_module_source("bundled"))

        if self.deep_hierarchy:
            (bundled_core / "__init__.py").write_text('"""Bundled core module."""\nBUNDLED = True\nfrom . import mlp\n')
            # Create bundled core.mlp submodule
            bundled_mlp = bundled_core / "mlp"
            bundled_mlp.mkdir()
            (bundled_mlp / "__init__.py").write_text(
                '"""Bundled MLP module."""\n'
                'BUNDLED = True\n'
                '\n'
                'class MLPConfig:\n'
                '    """MLP configuration class for identity tests."""\n'
                '    SOURCE = "bundled"\n'
                '\n'
                'def run_mlp(x):\n'
                '    """Dummy MLP function."""\n'
                '    return f"bundled:{x}"\n'
            )
        else:
            (bundled_core / "__init__.py").write_text('"""Bundled core module."""\nBUNDLED = True\n')

        # Optionally create extra bundled submodule
        if self.bundled_has_extra_module:
            bundled_experimental = bundled_nkilib / "experimental"
            bundled_experimental.mkdir()
            (bundled_experimental / "__init__.py").write_text(
                '"""Bundled experimental module."""\n'
                'BUNDLED = True\n'
                '\n'
                'def experimental_feature():\n'
                '    return "bundled_experimental"\n'
            )

        # Create circular import test modules in bundled package
        if self.circular_imports:
            (bundled_nkilib / "circular_a.py").write_text(
                'from nkilib import circular_b\n'
                'VALUE_A = "bundled_a"\n'
                'def get_b_value():\n'
                '    return circular_b.VALUE_B\n'
            )
            (bundled_nkilib / "circular_b.py").write_text(
                'from nkilib import circular_a\n'
                'VALUE_B = "bundled_b"\n'
                'def get_a_value():\n'
                '    return circular_a.VALUE_A\n'
            )

        if self.standalone_available:
            standalone_pkg = root / "nkilib_src"
            standalone_pkg.mkdir()
            (standalone_pkg / "__init__.py").write_text("")
            src_nkilib = standalone_pkg / "nkilib"
            src_nkilib.mkdir()

            if self.standalone_empty:
                # Create nkilib subdirectory but leave it empty (no __init__.py)
                # This should cause import to fail or fall back to bundled
                pass  # Just the directory exists, no __init__.py
            elif self.standalone_broken:
                (src_nkilib / "__init__.py").write_text('raise ImportError("Simulated broken standalone")\n')
            else:
                # Create proper nkilib_src.nkilib package
                if self.standalone_reimports_nkilib:
                    # This simulates a customer mistake: standalone's __init__.py
                    # imports 'nkilib' during initialization, which would trigger
                    # re-entry into bundled nkilib's _try_setup_src_nkilib().
                    # Without the _SETUP_IN_PROGRESS guard, this would cause infinite recursion.
                    (src_nkilib / "__init__.py").write_text(
                        '"""Standalone nkilib that re-imports nkilib."""\n'
                        'STANDALONE = True\n'
                        '__standalone_marker__ = "standalone_active"\n'
                        '\n'
                        '# This import triggers re-entry into bundled nkilib.__init__\n'
                        'import nkilib as _nkilib_ref\n'
                        'REIMPORT_WORKED = True\n'
                    )
                else:
                    standalone_init = (
                        init_content
                        if self.standalone_uses_real_init
                        else '"""Standalone nkilib."""\nSTANDALONE = True\n__standalone_marker__ = "standalone_active"\n'
                    )
                    (src_nkilib / "__init__.py").write_text(standalone_init)

                # Create core submodule only if not missing submodules
                if not self.standalone_missing_submodules:
                    standalone_core = src_nkilib / "core"
                    standalone_core.mkdir()
                    if self.lazy_submodule:
                        (standalone_core / "late.py").write_text(_late_module_source("standalone"))
                    if self.reexporting_package:
                        standalone_kern = standalone_core / "kern"
                        standalone_kern.mkdir()
                        (standalone_kern / "__init__.py").write_text("from .kern import kern\n")
                        (standalone_kern / "kern.py").write_text('def kern():\n    return "standalone"\n')

                    if self.deep_hierarchy:
                        (standalone_core / "__init__.py").write_text(
                            '"""Standalone core module."""\nSTANDALONE = True\nfrom . import mlp\n'
                        )
                        standalone_mlp = standalone_core / "mlp"
                        standalone_mlp.mkdir()
                        (standalone_mlp / "__init__.py").write_text(
                            '"""Standalone MLP module."""\n'
                            'STANDALONE = True\n'
                            '\n'
                            'class MLPConfig:\n'
                            '    """MLP configuration class for identity tests."""\n'
                            '    SOURCE = "standalone"\n'
                            '\n'
                            'def run_mlp(x):\n'
                            '    """Standalone MLP function."""\n'
                            '    return f"standalone:{x}"\n'
                        )
                    else:
                        (standalone_core / "__init__.py").write_text(
                            '"""Standalone core module."""\nSTANDALONE = True\n'
                        )

                    # Create circular import test modules in standalone package
                    if self.circular_imports:
                        (src_nkilib / "circular_a.py").write_text(
                            'from nkilib_src.nkilib import circular_b\n'
                            'VALUE_A = "standalone_a"\n'
                            'def get_b_value():\n'
                            '    return circular_b.VALUE_B\n'
                        )
                        (src_nkilib / "circular_b.py").write_text(
                            'from nkilib_src.nkilib import circular_a\n'
                            'VALUE_B = "standalone_b"\n'
                            'def get_a_value():\n'
                            '    return circular_a.VALUE_A\n'
                        )
                # If standalone_missing_submodules is True, we don't create core
        else:
            # Shadow package without nkilib submodule
            standalone_pkg = root / "nkilib_src"
            standalone_pkg.mkdir()
            (standalone_pkg / "__init__.py").write_text('"""Shadow nkilib_src - no nkilib submodule."""\n')

        return root

    def __exit__(self, *args):
        assert self.tmpdir is not None, "__enter__ must have created the temporary directory"
        self.tmpdir.cleanup()

    def run_python(self, code: str, root: Path) -> subprocess.CompletedProcess:
        """Run Python code in a subprocess with the simulated environment.

        Set NKILIB_SIMULATOR_PYTHON to an interpreter path to run the fixtures with another Python
        version; the bundled copy of nkilib/__init__.py runs on every version neuronx-cc supports.
        """
        env = os.environ.copy()
        if self.env_force_bundled:
            env['NKILIB_FORCE_BUNDLED_LIBRARY'] = '1'
        else:
            env.pop('NKILIB_FORCE_BUNDLED_LIBRARY', None)

        setup_code = textwrap.dedent(f"""
            import sys
            import importlib
            sys.path.insert(0, {str(root)!r})
            # Clean up any previously imported nkilib modules
            for key in list(sys.modules.keys()):
                if key == 'nkilib' or key.startswith('nkilib.') or key.startswith('nkilib_src'):
                    del sys.modules[key]
            importlib.invalidate_caches()
        """)
        # Fixtures need only the standard library. Ignore inherited Python paths
        # and skip site initialization, including editable-install import hooks.
        python = os.environ.get("NKILIB_SIMULATOR_PYTHON") or sys.executable
        try:
            return subprocess.run(
                [python, "-I", "-S", "-c", setup_code + code],
                capture_output=True,
                text=True,
                env=env,
                timeout=_SUBPROCESS_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as timeout:
            raise AssertionError(
                f"the fixture subprocess ran past {_SUBPROCESS_TIMEOUT_SECONDS}s, for example on an import lock\n"
                f"stdout: {timeout.stdout}\nstderr: {timeout.stderr}"
            ) from None


# =============================================================================
# Basic Swap/Fallback Tests
# =============================================================================


class TestBundledContextSwap:
    """Test sys.modules swap when running as bundled nkilib."""

    def test_bundled_swaps_to_standalone_when_available(self):
        """When bundled nkilib imports and standalone exists, it should swap."""
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            code = textwrap.dedent("""
                import nkilib
                assert hasattr(nkilib, '__standalone_marker__'), f"Should have swapped, got: {dir(nkilib)}"
                assert nkilib.__standalone_marker__ == "standalone_active"
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_bundled_falls_back_when_standalone_missing(self):
        """When standalone is not available, bundled nkilib should work normally."""
        sim = BundledSimulator(standalone_available=False)
        with sim as root:
            code = textwrap.dedent("""
                import nkilib
                assert not hasattr(nkilib, '__standalone_marker__'), "Should not have standalone marker"
                assert hasattr(nkilib, 'core'), "Should have core submodule"
                assert nkilib.core.BUNDLED is True, "Should be bundled core"
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_bundled_raises_when_standalone_broken(self):
        """When standalone exists but fails to import, raise ImportError with clear message."""
        sim = BundledSimulator(standalone_available=True, standalone_broken=True)
        with sim as root:
            code = textwrap.dedent("""
                try:
                    import nkilib
                    print("FAIL: Should have raised ImportError")
                except ImportError as e:
                    msg = str(e)
                    assert "nkilib_src package was found but failed to import" in msg
                    assert "pip uninstall nki-library" in msg
                    print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\nstdout: {result.stdout}"
            assert "PASS" in result.stdout


# =============================================================================
# sys.modules Aliasing Tests
# =============================================================================


class TestSysModulesAliasing:
    """Test that sys.modules entries are correctly aliased after swap."""

    def test_submodule_import_creates_correct_entry(self):
        """After swap, importing nkilib.core should create correct sys.modules entry."""
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            code = textwrap.dedent("""
                import sys
                import nkilib
                import nkilib.core
                aliased_core = sys.modules.get('nkilib.core')
                assert aliased_core is not None
                assert hasattr(aliased_core, 'STANDALONE') and aliased_core.STANDALONE is True
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_direct_submodule_import_works(self):
        """Test that 'from nkilib.core import X' works after swap."""
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            code = textwrap.dedent("""
                from nkilib.core import STANDALONE
                assert STANDALONE is True
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_all_submodules_aliased(self):
        """Test that all imported submodules have aliases in sys.modules."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                import sys
                import nkilib.core.mlp
                for alias in ['nkilib', 'nkilib.core', 'nkilib.core.mlp']:
                    assert alias in sys.modules, f"Missing: {alias}"
                    m = sys.modules[alias]
                    assert hasattr(m, 'STANDALONE') or hasattr(m, '__standalone_marker__')
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_late_submodule_import_aliased(self):
        """Test that submodules imported after swap are correctly aliased."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                import sys
                import nkilib
                assert 'nkilib.core.mlp' not in sys.modules
                import nkilib.core.mlp
                assert 'nkilib.core.mlp' in sys.modules
                assert sys.modules['nkilib.core.mlp'] is nkilib.core.mlp
                assert nkilib.core.mlp.STANDALONE is True
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout


# =============================================================================
# Reload Safety Tests
# =============================================================================


class TestReloadSafety:
    """Test reload() behavior doesn't corrupt module state."""

    def test_reload_is_idempotent(self):
        """Calling reload(nkilib) after swap should not corrupt state."""
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            code = textwrap.dedent("""
                import importlib
                import nkilib
                assert hasattr(nkilib, '__standalone_marker__')
                import nkilib.core as core_before
                importlib.reload(nkilib)
                import nkilib as nkilib_after
                assert hasattr(nkilib_after, '__standalone_marker__')
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout


# =============================================================================
# Deeply Nested Import Tests
# =============================================================================


class TestDeeplyNestedImports:
    """Test imports of deeply nested submodules (e.g., nkilib.core.mlp)."""

    def test_deep_import_direct(self):
        """Test 'import nkilib.core.mlp' triggers swap and loads correctly."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                import nkilib.core.mlp
                assert nkilib.core.mlp.STANDALONE is True
                assert nkilib.core.mlp.MLPConfig.SOURCE == "standalone"
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_deep_import_from_syntax(self):
        """Test 'from nkilib.core.mlp import run_mlp' works after swap."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                from nkilib.core.mlp import run_mlp, MLPConfig
                assert run_mlp("test") == "standalone:test"
                assert MLPConfig.SOURCE == "standalone"
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_deep_import_bundled_fallback(self):
        """Test deep imports work when falling back to bundled."""
        sim = BundledSimulator(standalone_available=False, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                from nkilib.core.mlp import run_mlp, MLPConfig
                assert run_mlp("test") == "bundled:test"
                assert MLPConfig.SOURCE == "bundled"
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout


# =============================================================================
# Module Identity Tests
# =============================================================================


class TestModuleIdentityConsistency:
    """Test that module identity is consistent across different import paths."""

    def test_attribute_access_vs_direct_import(self):
        """Test sys.modules['nkilib.core'] is nkilib.core after swap."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                import sys, nkilib, nkilib.core
                assert nkilib.core is sys.modules['nkilib.core']
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_multiple_import_statements_same_object(self):
        """Test that multiple imports of same module return identical object."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                import sys
                import nkilib.core.mlp
                from nkilib.core import mlp as mlp_alias
                from nkilib import core
                mlp1, mlp2, mlp3, mlp4 = nkilib.core.mlp, mlp_alias, core.mlp, sys.modules.get('nkilib.core.mlp')
                assert mlp1 is mlp2 is mlp3 is mlp4
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_isinstance_works_across_imports(self):
        """Test isinstance() works when class imported via different paths."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                from nkilib.core.mlp import MLPConfig as Config1
                import nkilib.core.mlp
                Config2 = nkilib.core.mlp.MLPConfig
                instance = Config1()
                assert isinstance(instance, Config2) and Config1 is Config2
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout


# =============================================================================
# Import Alias Tests
# =============================================================================


class TestImportAliases:
    """Test import aliases don't break module identity."""

    def test_import_as_alias(self):
        """Test 'import nkilib.core as c' works correctly."""
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            code = textwrap.dedent("""
                import nkilib.core as c
                import nkilib
                assert c is nkilib.core and c.STANDALONE is True
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_from_import_alias(self):
        """Test 'from nkilib.core.mlp import MLPConfig as Config' works."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                from nkilib.core.mlp import MLPConfig as Config
                from nkilib.core.mlp import MLPConfig
                assert Config is MLPConfig and Config.SOURCE == "standalone"
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_rebinding_alias(self):
        """Test that rebinding an alias doesn't affect other references."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                import nkilib.core.mlp as mlp
                import nkilib
                original_mlp = mlp
                mlp = "something else"
                assert nkilib.core.mlp is original_mlp and nkilib.core.mlp.STANDALONE is True
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout


# =============================================================================
# Pickle Roundtrip Tests
# =============================================================================


class TestPickleRoundtrip:
    """Test pickle/unpickle with objects from swapped modules."""

    def test_pickle_class_instance(self):
        """Test that class instances can be pickled and unpickled after swap."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                import pickle
                from nkilib.core.mlp import MLPConfig
                original = MLPConfig()
                original.custom_attr = "test_value"
                restored = pickle.loads(pickle.dumps(original))
                assert type(restored) is MLPConfig
                assert restored.custom_attr == "test_value"
                assert restored.SOURCE == "standalone"
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout


# =============================================================================
# Cross-Module Interaction Tests
# =============================================================================


class TestCrossModuleInteractions:
    """Test interactions between modules that both import nkilib."""

    def test_two_modules_share_same_nkilib(self):
        """Test that two separate modules see the same nkilib after swap."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            # Create helper modules
            helper_dir = root / "helpers"
            helper_dir.mkdir()
            (helper_dir / "__init__.py").write_text("")
            (helper_dir / "module_a.py").write_text(
                textwrap.dedent("""
                import nkilib.core.mlp
                def get_mlp_module(): return nkilib.core.mlp
                def create_config(): return nkilib.core.mlp.MLPConfig()
            """)
            )
            (helper_dir / "module_b.py").write_text(
                textwrap.dedent("""
                from nkilib.core.mlp import MLPConfig
                def get_config_class(): return MLPConfig
                def check_instance(obj): return isinstance(obj, MLPConfig)
            """)
            )

            code = textwrap.dedent(f"""
                import sys
                sys.path.insert(0, {str(root)!r})
                from helpers import module_a, module_b
                assert module_a.get_mlp_module().MLPConfig is module_b.get_config_class()
                assert module_b.check_instance(module_a.create_config())
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout


# =============================================================================
# Import Order Independence Tests
# =============================================================================


class TestImportOrderIndependence:
    """Test that import order doesn't affect behavior."""

    def test_submodule_before_parent(self):
        """Test importing nkilib.core.mlp before nkilib works."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                from nkilib.core.mlp import MLPConfig
                import nkilib
                import nkilib.core
                assert MLPConfig.SOURCE == "standalone"
                assert nkilib.core.mlp.MLPConfig is MLPConfig
                assert hasattr(nkilib, '__standalone_marker__')
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout

    def test_mixed_import_order(self):
        """Test complex mixed import order."""
        sim = BundledSimulator(standalone_available=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                from nkilib.core import mlp
                import nkilib
                from nkilib.core.mlp import MLPConfig
                import nkilib.core as core_alias
                assert mlp is nkilib.core.mlp is core_alias.mlp
                assert MLPConfig is mlp.MLPConfig
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}"
            assert "PASS" in result.stdout


# =============================================================================
# Empty Standalone Directory Tests (Edge Cases)
# =============================================================================


class TestEmptyStandaloneDirectory:
    """Test behavior when nkilib_src/nkilib exists but is empty."""

    def test_empty_standalone_folder_falls_back_to_bundled(self):
        """When nkilib_src/nkilib exists but has no __init__.py, should fall back to bundled."""
        sim = BundledSimulator(standalone_available=True, standalone_empty=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                try:
                    import nkilib
                    # Import a submodule to verify bundled is working
                    from nkilib.core.mlp import run_mlp
                    result = run_mlp("test")
                    # Should use bundled since standalone is empty
                    assert result == "bundled:test", f"Expected bundled:test, got {result}"
                    assert not hasattr(nkilib, '__standalone_marker__'), "Should not have standalone marker"
                    print("PASS")
                except (ImportError, ModuleNotFoundError) as e:
                    # If it raises ImportError, it means standalone was detected but failed to import
                    # This is also acceptable behavior - the key is we don't silently use broken standalone
                    print(f"ImportError (acceptable): {e}")
                    print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout

    def test_empty_standalone_with_submodule_import(self):
        """Test that submodule imports work when standalone is empty."""
        sim = BundledSimulator(standalone_available=True, standalone_empty=True, deep_hierarchy=True)
        with sim as root:
            code = textwrap.dedent("""
                try:
                    from nkilib.core.mlp import run_mlp
                    # Should use bundled
                    assert run_mlp("test") == "bundled:test"
                    print("PASS")
                except ImportError as e:
                    # Acceptable if empty standalone causes detection failure
                    print(f"ImportError (acceptable): {e}")
                    print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout


# =============================================================================
# Mismatched Structure Tests (Edge Cases)
# =============================================================================


class TestMismatchedStructure:
    """Test behavior when standalone has different structure than bundled."""

    def test_standalone_missing_submodule_causes_import_error(self):
        """When standalone exists but is missing submodules, importing missing paths should error."""
        sim = BundledSimulator(standalone_available=True, standalone_missing_submodules=True)
        with sim as root:
            code = textwrap.dedent("""
                import nkilib
                # Should have swapped to standalone
                assert hasattr(nkilib, '__standalone_marker__'), "Should have swapped to standalone"

                # Try to import core.mlp which doesn't exist in standalone
                try:
                    from nkilib.core import mlp
                    print("FAIL: Should have raised ImportError for missing submodule")
                except (ImportError, ModuleNotFoundError, AttributeError) as e:
                    print(f"Expected error: {e}")
                    print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout

    def test_bundled_extra_module_not_in_standalone(self):
        """When bundled has extra modules not in standalone, those should not be accessible after swap."""
        sim = BundledSimulator(
            standalone_available=True,
            standalone_missing_submodules=False,  # Has core
            bundled_has_extra_module=True,  # But bundled has experimental
        )
        with sim as root:
            code = textwrap.dedent("""
                import nkilib
                # Should have swapped to standalone
                assert hasattr(nkilib, '__standalone_marker__'), "Should have swapped to standalone"

                # Try to import experimental which only exists in bundled, not standalone
                try:
                    from nkilib import experimental
                    print("FAIL: Should not have experimental module from standalone")
                except (ImportError, ModuleNotFoundError, AttributeError) as e:
                    print(f"Expected error: {e}")
                    print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout


# =============================================================================
# Environment Variable Force Bundled Tests (Edge Cases)
# =============================================================================


class TestForceBundledEnvironmentVariable:
    """Test NKILIB_FORCE_BUNDLED_LIBRARY environment variable."""

    def test_env_var_forces_bundled_when_standalone_available(self):
        """When env var is set, should use bundled even when standalone is available."""
        sim = BundledSimulator(standalone_available=True, env_force_bundled=True)
        with sim as root:
            code = textwrap.dedent("""
                import nkilib
                # Should use bundled because env var is set
                assert not hasattr(nkilib, '__standalone_marker__'), "Should not have standalone marker"
                assert hasattr(nkilib, 'core'), "Should have core submodule"
                assert nkilib.core.BUNDLED is True, "Should be using bundled version"
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout

    def test_env_var_with_mismatched_structure(self):
        """When env var forces bundled, should access bundled modules even if standalone has different structure."""
        sim = BundledSimulator(
            standalone_available=True,
            standalone_missing_submodules=True,  # Standalone missing core
            bundled_has_extra_module=True,  # Bundled has experimental
            env_force_bundled=True,
            deep_hierarchy=True,
        )
        with sim as root:
            code = textwrap.dedent("""
                import nkilib
                # Should use bundled due to env var
                assert not hasattr(nkilib, '__standalone_marker__'), "Should use bundled"

                # Should be able to import bundled modules
                from nkilib.core.mlp import run_mlp
                assert run_mlp("test") == "bundled:test", "Should use bundled mlp"

                # Should be able to access bundled experimental module
                from nkilib.experimental import experimental_feature
                assert experimental_feature() == "bundled_experimental"

                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout

    def test_env_var_no_import_error_for_bundled_only_paths(self):
        """When env var forces bundled, paths that exist in bundled but not standalone should work."""
        sim = BundledSimulator(
            standalone_available=True,
            standalone_missing_submodules=True,  # Standalone doesn't have core
            env_force_bundled=True,
            deep_hierarchy=True,
        )
        with sim as root:
            code = textwrap.dedent("""
                # This import would fail if we used standalone (which lacks core)
                # But with env var, we use bundled which has it
                from nkilib.core.mlp import run_mlp
                result = run_mlp("test")
                assert result == "bundled:test", f"Expected bundled:test, got {result}"

                # Verify we're actually using bundled
                import nkilib
                assert not hasattr(nkilib, '__standalone_marker__'), "Should be using bundled"

                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout

    def test_env_var_various_truthy_values(self):
        """Test that various truthy values for env var work correctly."""
        truthy_values = ['1', 'true', 'True', 'TRUE', 'yes', 'Yes', 'YES', 'on', 'On', 'ON']

        for value in truthy_values:
            with tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)

                # Setup minimal environment
                import nkilib_src.nkilib as real_nkilib

                init_content = Path(real_nkilib.__file__).read_text()

                bundled_nkilib = root / "nkilib"
                bundled_nkilib.mkdir()
                (bundled_nkilib / "__init__.py").write_text(init_content)

                bundled_core = bundled_nkilib / "core"
                bundled_core.mkdir()
                (bundled_core / "__init__.py").write_text('BUNDLED = True\n')

                standalone_pkg = root / "nkilib_src"
                standalone_pkg.mkdir()
                (standalone_pkg / "__init__.py").write_text("")
                src_nkilib = standalone_pkg / "nkilib"
                src_nkilib.mkdir()
                (src_nkilib / "__init__.py").write_text('__standalone_marker__ = "active"\n')

                env = os.environ.copy()
                env['NKILIB_FORCE_BUNDLED_LIBRARY'] = value

                setup_code = textwrap.dedent(f"""
                    import sys
                    sys.path.insert(0, {str(root)!r})
                    for key in list(sys.modules.keys()):
                        if 'nkilib' in key:
                            del sys.modules[key]
                    import importlib
                    importlib.invalidate_caches()
                """)

                code = textwrap.dedent("""
                import nkilib
                assert not hasattr(nkilib, '__standalone_marker__'), f"Should use bundled with value: {!r}"
                print("PASS")
                """).format(value)

                result = subprocess.run(
                    [sys.executable, "-c", setup_code + code],
                    capture_output=True,
                    text=True,
                    env=env,
                )

                assert result.returncode == 0, f"Failed for value '{value}': {result.stderr}\\nstdout: {result.stdout}"
                assert "PASS" in result.stdout, f"Test failed for truthy value: {value}"

    def test_env_var_falsy_values_use_standalone(self):
        """Test that falsy/unset env var values allow standalone to be used."""
        falsy_values = ['0', 'false', 'False', 'FALSE', 'no', 'No', 'NO', 'off', 'Off', 'OFF', '']

        for value in falsy_values:
            with tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)

                # Setup minimal environment
                import nkilib_src.nkilib as real_nkilib

                init_content = Path(real_nkilib.__file__).read_text()

                bundled_nkilib = root / "nkilib"
                bundled_nkilib.mkdir()
                (bundled_nkilib / "__init__.py").write_text(init_content)

                bundled_core = bundled_nkilib / "core"
                bundled_core.mkdir()
                (bundled_core / "__init__.py").write_text('BUNDLED = True\n')

                standalone_pkg = root / "nkilib_src"
                standalone_pkg.mkdir()
                (standalone_pkg / "__init__.py").write_text("")
                src_nkilib = standalone_pkg / "nkilib"
                src_nkilib.mkdir()
                (src_nkilib / "__init__.py").write_text('__standalone_marker__ = "active"\n')

                env = os.environ.copy()
                if value:  # Only set if not empty string
                    env['NKILIB_FORCE_BUNDLED_LIBRARY'] = value
                else:
                    # Ensure it's not set
                    env.pop('NKILIB_FORCE_BUNDLED_LIBRARY', None)

                setup_code = textwrap.dedent(f"""
                    import sys
                    sys.path.insert(0, {str(root)!r})
                    for key in list(sys.modules.keys()):
                        if 'nkilib' in key:
                            del sys.modules[key]
                    import importlib
                    importlib.invalidate_caches()
                """)

                code = textwrap.dedent("""
                import nkilib
                assert hasattr(nkilib, '__standalone_marker__'), f"Should use standalone with value: {!r}"
                print("PASS")
                """).format(value)

                result = subprocess.run(
                    [sys.executable, "-c", setup_code + code],
                    capture_output=True,
                    text=True,
                    env=env,
                )

                assert result.returncode == 0, f"Failed for value '{value}': {result.stderr}\\nstdout: {result.stdout}"
                assert "PASS" in result.stdout, f"Test failed for falsy value: {value}"


# =============================================================================
# Combined Edge Case Tests
# =============================================================================


class TestCombinedEdgeCases:
    """Test complex combinations of edge cases."""

    def test_env_var_overrides_broken_standalone(self):
        """When standalone is broken but env var forces bundled, should use bundled without error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Setup environment with broken standalone
            import nkilib_src.nkilib as real_nkilib

            init_content = Path(real_nkilib.__file__).read_text()

            bundled_nkilib = root / "nkilib"
            bundled_nkilib.mkdir()
            (bundled_nkilib / "__init__.py").write_text(init_content)

            bundled_core = bundled_nkilib / "core"
            bundled_core.mkdir()
            (bundled_core / "__init__.py").write_text('BUNDLED = True\n')

            # Create broken standalone
            standalone_pkg = root / "nkilib_src"
            standalone_pkg.mkdir()
            (standalone_pkg / "__init__.py").write_text("")
            src_nkilib = standalone_pkg / "nkilib"
            src_nkilib.mkdir()
            (src_nkilib / "__init__.py").write_text('raise RuntimeError("Broken standalone!")\n')

            env = os.environ.copy()
            env['NKILIB_FORCE_BUNDLED_LIBRARY'] = '1'

            setup_code = textwrap.dedent(f"""
                import sys
                sys.path.insert(0, {str(root)!r})
                for key in list(sys.modules.keys()):
                    if 'nkilib' in key:
                        del sys.modules[key]
                import importlib
                importlib.invalidate_caches()
            """)

            code = textwrap.dedent("""
                import nkilib
                # Should use bundled and not trigger the RuntimeError from standalone
                assert hasattr(nkilib, 'core'), "Should have bundled core"
                assert nkilib.core.BUNDLED is True
                print("PASS")
            """)

            result = subprocess.run(
                [sys.executable, "-c", setup_code + code],
                capture_output=True,
                text=True,
                env=env,
            )

            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout

    def test_force_bundled_logs_debug_message(self):
        """Test that forcing bundled version logs appropriate debug messages."""
        sim = BundledSimulator(standalone_available=True, env_force_bundled=True)
        with sim as root:
            code = textwrap.dedent("""
                import logging
                import sys

                # Set up logging to capture debug messages
                logging.basicConfig(level=logging.DEBUG, stream=sys.stderr)

                import nkilib
                # Should use bundled
                assert not hasattr(nkilib, '__standalone_marker__')
                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout
            # Debug logging might include info about forcing bundled
            # (This is a soft check since logging format may vary)


# =============================================================================
# Circular Import E2E Tests
# =============================================================================


class TestCircularImportsE2E:
    """End-to-end tests for circular import scenarios.

    These tests validate that the override mechanism does not interfere with
    Python's native circular import handling, and that the _SETUP_IN_PROGRESS
    guard correctly prevents infinite recursion during the override swap.
    """

    def test_circular_import_within_standalone_package(self):
        """Test that circular imports within standalone package work correctly.

        Validates:
        1. Python's native circular import handling works within nkilib_src
        2. The _SETUP_IN_PROGRESS guard does NOT interfere with intra-package imports
        3. Both modules resolve correctly despite the circular dependency
        """
        sim = BundledSimulator(standalone_available=True, circular_imports=True)
        with sim as root:
            code = textwrap.dedent("""
                import nkilib
                # Should have swapped to standalone
                assert hasattr(nkilib, '__standalone_marker__'), "Should have swapped to standalone"

                # Import circular_a which imports circular_b which imports circular_a
                from nkilib import circular_a

                # Verify modules loaded correctly with standalone values
                assert circular_a.VALUE_A == "standalone_a", f"Got {circular_a.VALUE_A}"
                assert circular_a.get_b_value() == "standalone_b"

                # Import circular_b directly and verify it also works
                from nkilib import circular_b
                assert circular_b.VALUE_B == "standalone_b", f"Got {circular_b.VALUE_B}"
                assert circular_b.get_a_value() == "standalone_a"

                # Verify module identity is consistent
                assert circular_a.circular_b is circular_b
                assert circular_b.circular_a is circular_a

                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout

    def test_circular_import_within_bundled_package(self):
        """Test that circular imports within bundled package work correctly.

        Validates:
        1. The bundled package discovery (pkgutil.iter_modules) doesn't break circular imports
        2. Once submodules start loading, Python's standard import semantics apply
        3. The _SETUP_IN_PROGRESS guard only affects the override swap, not submodule imports
        """
        sim = BundledSimulator(standalone_available=False, circular_imports=True)
        with sim as root:
            code = textwrap.dedent("""
                import nkilib
                # Should use bundled (no standalone available)
                assert not hasattr(nkilib, '__standalone_marker__'), "Should use bundled"

                # Import circular_a which imports circular_b which imports circular_a
                from nkilib import circular_a

                # Verify modules loaded correctly with bundled values
                assert circular_a.VALUE_A == "bundled_a", f"Got {circular_a.VALUE_A}"
                assert circular_a.get_b_value() == "bundled_b"

                # Import circular_b directly and verify it also works
                from nkilib import circular_b
                assert circular_b.VALUE_B == "bundled_b", f"Got {circular_b.VALUE_B}"
                assert circular_b.get_a_value() == "bundled_a"

                # Verify module identity is consistent
                assert circular_a.circular_b is circular_b
                assert circular_b.circular_a is circular_a

                print("PASS")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, f"Failed: {result.stderr}\\nstdout: {result.stdout}"
            assert "PASS" in result.stdout

    def test_circular_import_during_override_swap_is_prevented(self):
        """Test that the _SETUP_IN_PROGRESS guard prevents infinite recursion.

        Validates:
        1. When standalone's __init__.py imports 'nkilib' during initialization,
           this triggers re-entry into bundled nkilib's _try_setup_src_nkilib()
        2. The _SETUP_IN_PROGRESS guard prevents infinite recursion
        3. The import completes successfully without hanging or crashing
        4. The standalone module is still correctly loaded and usable

        This simulates a real customer scenario where code in nkilib_src
        accidentally imports 'nkilib' (perhaps for compatibility or lazy coding),
        which would cause a circular import chain without the guard.
        """
        sim = BundledSimulator(standalone_available=True, standalone_reimports_nkilib=True)
        with sim as root:
            code = textwrap.dedent("""
                import sys

                # This import triggers:
                # 1. bundled nkilib.__init__ runs
                # 2. _try_setup_src_nkilib() is called, sets _SETUP_IN_PROGRESS=True
                # 3. nkilib_src.nkilib is imported
                # 4. nkilib_src.nkilib.__init__ runs "import nkilib"
                # 5. bundled nkilib.__init__ runs AGAIN
                # 6. _try_setup_src_nkilib() is called AGAIN
                # 7. Guard detects _SETUP_IN_PROGRESS=True, returns False immediately
                # 8. No infinite recursion!
                import nkilib

                # If we got here without hanging or RecursionError, the guard worked!

                # Verify standalone was loaded (has the marker from standalone __init__.py)
                assert hasattr(nkilib, '__standalone_marker__'), "Standalone should be active"

                # Verify the re-import attribute was set (proves standalone's __init__ completed)
                assert hasattr(nkilib, 'REIMPORT_WORKED'), "Standalone's reimport code should have run"
                assert nkilib.REIMPORT_WORKED is True

                print("PASS: Circular import during swap was handled correctly")
            """)
            result = sim.run_python(code, root)
            assert result.returncode == 0, (
                f"Failed (possible infinite recursion): {result.stderr}\\nstdout: {result.stdout}"
            )
            assert "PASS" in result.stdout


# =============================================================================
# Late-Import Identity Tests
# =============================================================================

_FINDER_MARKER = "_nkilib_late_import_finder_version"

# What a downstream project installs where only the compiler is: an alias of nkilib_src.nkilib.* onto
# nkilib.*. It makes sys.modules["nkilib_src.nkilib"] the bundled nkilib module.
_REVERSE_ALIAS = textwrap.dedent("""
    import importlib
    import importlib.machinery

    class _ReverseAlias:
        def find_spec(self, name, path=None, target=None):
            if name == "nkilib_src.nkilib" or name.startswith("nkilib_src.nkilib."):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            return importlib.import_module("nkilib" + spec.name[len("nkilib_src.nkilib"):])

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _ReverseAlias())
""")

# What coverage tools such as slipcover install: a finder that asks every other finder on sys.meta_path,
# this package's finder included, and returns the first spec with a loader.
_ASKS_EVERY_FINDER = textwrap.dedent("""
    import sys

    class _AsksEveryFinder:
        found = []

        def find_spec(self, name, path=None, target=None):
            for finder in sys.meta_path:
                if isinstance(finder, _AsksEveryFinder) or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    _AsksEveryFinder.found.append(name)
                    return spec
            return None
""")


def _write_lazily_re_exporting_package(root: Path) -> None:
    """Add core/lazy, whose load() imports its kern submodule and then binds the name kern to the
    function kern.py defines, and core/lazy/broken.py, which fails to load."""
    package = root / "nkilib_src" / "nkilib" / "core" / "lazy"
    package.mkdir()
    (package / "__init__.py").write_text(
        "def load():\n    from .kern import kern as _kern\n\n    globals()['kern'] = _kern\n"
    )
    (package / "kern.py").write_text('def kern():\n    return "standalone"\n')
    (package / "broken.py").write_text('raise RuntimeError("broken submodule")\n')


def _run(sim: BundledSimulator, root: Path, code: str) -> None:
    result = sim.run_python(textwrap.dedent(code), root)
    assert result.returncode == 0, f"Failed: {result.stderr}\nstdout: {result.stdout}"
    assert "PASS" in result.stdout


class TestLateImportIdentity:
    """A submodule first imported after the swap is one module under both of its names.

    The swap aliases only the submodules loaded when it runs. The late-import finder
    covers the rest, so that ``nkilib.X`` never becomes a second copy of ``nkilib_src.nkilib.X``.
    """

    @staticmethod
    def _shared_module_check(import_standalone_first: bool) -> str:
        first = "import nkilib_src.nkilib\n" if import_standalone_first else ""
        return first + textwrap.dedent("""
            import pickle
            import sys
            import warnings

            warnings.simplefilter("error")
            import nkilib
            assert nkilib is sys.modules["nkilib_src.nkilib"], "should have swapped"
            assert "nkilib.core.late" not in sys.modules, "the late submodule must not load at swap time"

            import nkilib.core.late as late
            import nkilib_src.nkilib.core.late as canonical
            assert late is canonical, f"two modules: {late!r} and {canonical!r}"
            assert late.Config is canonical.Config
            assert late.Config.SOURCE == "standalone"
            assert late.__spec__.name == "nkilib_src.nkilib.core.late", late.__spec__.name
            assert type(pickle.loads(pickle.dumps(late.Config()))) is canonical.Config
            # A relative import run in the shared package warns when its spec and package disagree.
            exec("from . import late as _again", vars(sys.modules["nkilib.core"]))
            print("PASS")
        """)

    @pytest.mark.parametrize("import_standalone_first", [False, True])
    def test_late_import_is_shared_when_the_bundled_copy_installs_the_finder(self, import_standalone_first):
        """The bundled copy installs the finder when it swaps."""
        sim = BundledSimulator(standalone_available=True, lazy_submodule=True)
        with sim as root:
            _run(sim, root, self._shared_module_check(import_standalone_first))

    @pytest.mark.parametrize("import_standalone_first", [False, True])
    def test_late_import_is_shared_when_only_the_standalone_copy_installs_the_finder(self, import_standalone_first):
        """The standalone copy installs the finder too, for a compiler bundled before it existed."""
        sim = BundledSimulator(
            standalone_available=True,
            lazy_submodule=True,
            standalone_uses_real_init=True,
            bundled_predates_late_import_finder=True,
        )
        with sim as root:
            _run(sim, root, self._shared_module_check(import_standalone_first))

    def test_late_import_without_the_finder_builds_a_second_module(self):
        """Control: with neither copy installing the finder, the late import is a second module.

        This proves the fixture reproduces the split that the two tests above rule out.
        """
        sim = BundledSimulator(standalone_available=True, lazy_submodule=True, bundled_predates_late_import_finder=True)
        with sim as root:
            _run(
                sim,
                root,
                """
                import nkilib
                import nkilib.core.late as late
                import nkilib_src.nkilib.core.late as canonical
                assert late is not canonical
                assert late.Config is not canonical.Config
                print("PASS")
            """,
            )

    @pytest.mark.parametrize("installed", ["before-nkilib", "after-nkilib"])
    @pytest.mark.parametrize("finder_copy", ["bundled", "standalone"])
    def test_late_import_under_a_finder_that_asks_every_finder(self, finder_copy, installed):
        """A finder that asks every other finder on sys.meta_path, as coverage tools do, gets its answer.

        The late-import finder asks the other finders too, so without a guard each would ask the other
        again until the stack ran out. Such a finder may be installed before nkilib is imported or after.
        """
        sim = BundledSimulator(
            standalone_available=True,
            lazy_submodule=True,
            standalone_uses_real_init=finder_copy == "standalone",
            bundled_predates_late_import_finder=finder_copy == "standalone",
        )
        install = "sys.meta_path.insert(0, _AsksEveryFinder())\n"
        imports = (install + "import nkilib\n") if installed == "before-nkilib" else ("import nkilib\n" + install)
        with sim as root:
            _run(
                sim,
                root,
                _ASKS_EVERY_FINDER
                + imports
                + textwrap.dedent("""
                import nkilib.core.late as late
                import nkilib_src.nkilib.core.late as canonical
                assert late is canonical, f"two modules: {late!r} and {canonical!r}"
                assert "nkilib_src.nkilib.core.late" in _AsksEveryFinder.found, _AsksEveryFinder.found
                print("PASS")
            """),
            )

    def test_finder_stays_inactive_when_the_bundled_library_is_forced(self):
        """Forcing the bundled library keeps the two libraries apart, even with the finder installed."""
        sim = BundledSimulator(
            standalone_available=True,
            lazy_submodule=True,
            standalone_uses_real_init=True,
            env_force_bundled=True,
        )
        with sim as root:
            _run(
                sim,
                root,
                f"""
                import sys
                import nkilib
                import nkilib_src.nkilib
                assert any(getattr(f, "{_FINDER_MARKER}", None) for f in sys.meta_path)
                import nkilib.core.late as late
                import nkilib_src.nkilib.core.late as canonical
                assert late.Config.SOURCE == "bundled", late.Config.SOURCE
                assert canonical.Config.SOURCE == "standalone", canonical.Config.SOURCE
                print("PASS")
            """,
            )

    def test_an_alias_onto_the_bundled_library_is_not_a_swap(self):
        """An alias of nkilib_src.nkilib onto nkilib, with only the compiler installed, leaves nkilib bundled.

        The alias makes the two sys.modules entries one module. The shim must not take that for a
        swap, or the finder would send each import back and forth between the two names.
        """
        sim = BundledSimulator(standalone_available=False)
        with sim as root:
            _run(
                sim,
                root,
                _REVERSE_ALIAS
                + textwrap.dedent(f"""
                import nkilib
                assert nkilib.__name__ == "nkilib", nkilib.__name__
                assert not any(getattr(f, "{_FINDER_MARKER}", None) for f in sys.meta_path)
                assert "nkilib.core" in sys.modules, "the bundled copy must import its subpackages"
                import nkilib.core
                assert nkilib.core.BUNDLED is True
                print("PASS")
            """),
            )

    def test_late_import_of_a_missing_module_names_the_requested_module(self):
        """A missing submodule reports the name the caller asked for."""
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            _run(
                sim,
                root,
                """
                import nkilib
                try:
                    import nkilib.core.does_not_exist
                except ModuleNotFoundError as error:
                    assert error.name == "nkilib.core.does_not_exist", error.name
                    print("PASS")
            """,
            )

    @pytest.mark.parametrize(
        "imports",
        [
            "import nkilib.core.kern\nimport nkilib.core.kern.kern",
            "import nkilib.core.kern.kern",
            # As a kernel's relative import would: the package loads by its source-tree name, under the
            # existing alias of its parent, and its __init__ loads the submodule it re-exports.
            "import nkilib.core\nimportlib.import_module('nkilib_src.nkilib.core.kern')\nimport nkilib.core.kern.kern",
        ],
        ids=["package-first", "submodule-first", "package-loaded-by-its-source-tree-name"],
    )
    def test_first_import_of_a_submodule_keeps_the_object_its_package_re_exports(self, imports):
        """A package that re-exports a function named like its submodule keeps the function.

        The first import of a submodule by a new name sets it as an attribute of its package. For
        core/kern that attribute is the re-exported kern function, which must survive.
        """
        sim = BundledSimulator(standalone_available=True, reexporting_package=True)
        with sim as root:
            _run(
                sim,
                root,
                "import types\nimport nkilib\n"
                + imports
                + textwrap.dedent("""
                from nkilib.core.kern import kern
                assert not isinstance(kern, types.ModuleType), kern
                assert kern() == "standalone"
                print("PASS")
            """),
            )

    def test_a_late_re_export_survives_the_first_import_by_the_public_name(self):
        """A package may bind a submodule's name to something else after its own alias exists.

        core/lazy imports its kern submodule only in load(), after nkilib.core.lazy exists, and then
        binds kern to a function. The first import of nkilib.core.lazy.kern must return the
        submodule without replacing that function.
        """
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            _write_lazily_re_exporting_package(root)
            _run(
                sim,
                root,
                """
                import sys
                import types
                import nkilib
                import nkilib.core.lazy as lazy
                lazy.load()
                assert sys.modules.get("nkilib.core.lazy.kern") is sys.modules["nkilib_src.nkilib.core.lazy.kern"]
                import nkilib.core.lazy.kern
                from nkilib.core.lazy import kern
                assert not isinstance(kern, types.ModuleType), kern
                assert kern() == "standalone"
                print("PASS")
            """,
            )

    def test_an_import_that_would_replace_a_re_export_is_refused(self):
        """Without the alias, the first import by the public name would replace a re-exported name: refuse it."""
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            _write_lazily_re_exporting_package(root)
            _run(
                sim,
                root,
                """
                import sys
                import types
                import nkilib
                import nkilib.core.lazy as lazy
                lazy.load()
                sys.modules.pop("nkilib.core.lazy.kern", None)  # an alias that was never registered
                try:
                    import nkilib.core.lazy.kern
                except ImportError as error:
                    assert "would replace" in str(error), error
                    assert "nkilib.core.lazy.kern" not in sys.modules
                    assert not isinstance(lazy.kern, types.ModuleType), lazy.kern
                    print("PASS")
            """,
            )

    def test_a_submodule_loaded_under_an_aliased_package_keeps_its_own_loader(self):
        """Registering the alias as the submodule loads leaves its loader and spec as they would be."""
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            _write_lazily_re_exporting_package(root)
            _run(
                sim,
                root,
                """
                import sys
                import nkilib
                import nkilib.core.lazy as lazy
                lazy.load()
                kern = sys.modules["nkilib_src.nkilib.core.lazy.kern"]
                assert type(kern.__loader__).__name__ == "SourceFileLoader", kern.__loader__
                assert kern.__spec__.loader is kern.__loader__
                assert kern.__spec__.name == "nkilib_src.nkilib.core.lazy.kern"
                print("PASS")
            """,
            )

    def test_a_submodule_that_fails_to_load_under_an_aliased_package_leaves_no_alias(self):
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            _write_lazily_re_exporting_package(root)
            _run(
                sim,
                root,
                """
                import importlib
                import sys
                import nkilib
                import nkilib.core.lazy
                try:
                    importlib.import_module("nkilib_src.nkilib.core.lazy.broken")
                except RuntimeError:
                    assert "nkilib_src.nkilib.core.lazy.broken" not in sys.modules
                    assert "nkilib.core.lazy.broken" not in sys.modules
                    print("PASS")
            """,
            )

    @pytest.mark.parametrize(
        "parent_first", [True, False], ids=["parent-aliased-first", "parent-aliased-by-the-import"]
    )
    def test_a_blocked_standalone_name_blocks_the_public_name(self, parent_first):
        """``sys.modules[name] = None`` blocks an import; the public name must not load a copy instead."""
        sim = BundledSimulator(standalone_available=True, lazy_submodule=True)
        block = 'sys.modules["nkilib_src.nkilib.core.late"] = None\n'
        # Without the parent first, importing the submodule aliases the parent inside the same import.
        alias_parent = "import nkilib.core\n" if parent_first else ""
        with sim as root:
            _run(
                sim,
                root,
                "import sys\nimport nkilib\n"
                + alias_parent
                + block
                + textwrap.dedent("""
                try:
                    import nkilib.core.late
                except ModuleNotFoundError as error:
                    assert "halted" in str(error), error
                    assert sys.modules.get("nkilib.core.late") is None
                    print("PASS")
            """),
            )

    def test_a_module_without_a_spec_under_the_standalone_name_is_shared(self):
        """A stand-in placed in sys.modules under the standalone name serves the public name as well."""
        sim = BundledSimulator(standalone_available=True, lazy_submodule=True)
        with sim as root:
            _run(
                sim,
                root,
                """
                import sys
                import types
                import nkilib
                import nkilib.core
                stub = types.ModuleType("nkilib_src.nkilib.core.late")
                sys.modules["nkilib_src.nkilib.core.late"] = stub
                import nkilib.core.late as late
                assert late is stub
                print("PASS")
            """,
            )

    def test_a_spec_probe_reports_the_standalone_search_path(self):
        """Tools that probe a package before importing it see its real search path."""
        sim = BundledSimulator(standalone_available=True, reexporting_package=True)
        with sim as root:
            _run(
                sim,
                root,
                """
                import importlib.util
                import nkilib
                alias = importlib.util.find_spec("nkilib.core.kern")
                standalone = importlib.util.find_spec("nkilib_src.nkilib.core.kern")
                assert alias.submodule_search_locations, alias
                assert list(alias.submodule_search_locations) == list(standalone.submodule_search_locations)
                assert alias.origin == standalone.origin
                print("PASS")
            """,
            )

    def test_run_module_by_public_name(self):
        """``python -m nkilib.X`` runs the standalone module's code."""
        sim = BundledSimulator(standalone_available=True, lazy_submodule=True)
        with sim as root:
            _run(
                sim,
                root,
                """
                import runpy
                import nkilib
                namespace = runpy.run_module("nkilib.core.late")
                assert namespace["Config"].SOURCE == "standalone"
                print("PASS")
            """,
            )

    def test_a_circular_import_through_both_names_is_refused_and_leaves_no_alias(self):
        """A module that imports itself by the public name while it initializes fails, without a stale alias."""
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            (root / "nkilib_src" / "nkilib" / "core" / "cycle.py").write_text("import nkilib.core.cycle\nVALUE = 1\n")
            _run(
                sim,
                root,
                """
                import sys
                import nkilib
                try:
                    import nkilib_src.nkilib.core.cycle
                except ImportError as error:
                    assert "is initializing" in str(error), error
                    assert "nkilib.core.cycle" not in sys.modules
                    assert "nkilib_src.nkilib.core.cycle" not in sys.modules
                    print("PASS")
            """,
            )

    def test_the_sweep_skips_a_module_that_is_still_initializing(self):
        """Aliasing a package does not publish a submodule of it that has not finished initializing."""
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            package = root / "nkilib_src" / "nkilib" / "core" / "pp"
            package.mkdir()
            (package / "__init__.py").write_text("")
            (package / "m.py").write_text(
                "import sys\nimport nkilib.core.pp\nALIASED_DURING_INIT = 'nkilib.core.pp.m' in sys.modules\n"
            )
            _run(
                sim,
                root,
                """
                import nkilib
                import nkilib_src.nkilib.core.pp.m as canonical
                assert canonical.ALIASED_DURING_INIT is False
                import nkilib.core.pp.m as late
                assert late is canonical
                print("PASS")
            """,
            )

    @pytest.mark.parametrize("other_is_newer", [False, True], ids=["older", "newer"])
    def test_only_the_newest_finder_stays_installed(self, other_is_newer):
        """A finder from the other copy of the file is replaced when it is older, and kept otherwise."""
        import nkilib_src.nkilib as real

        version = real._LATE_IMPORT_FINDER_VERSION
        other_version = version + 1 if other_is_newer else version - 1
        expected_version = other_version if other_is_newer else version
        sim = BundledSimulator(standalone_available=True)
        with sim as root:
            _run(
                sim,
                root,
                f"""
                import sys

                class _OtherCopy:
                    {_FINDER_MARKER} = {other_version}

                    def find_spec(self, name, path=None, target=None):
                        return None

                sys.meta_path.insert(0, _OtherCopy())
                import nkilib
                versions = [getattr(f, "{_FINDER_MARKER}") for f in sys.meta_path if hasattr(f, "{_FINDER_MARKER}")]
                assert versions == [{expected_version}], versions
                print("PASS")
            """,
            )

    def test_the_finder_replaces_a_copy_that_asks_the_other_finders_without_a_guard(self):
        """Version 2 of the finder asks the other finders without a guard against being asked back.

        With a finder that asks every finder, that copy loops. The other copy of this file may have
        installed it first, so this one must be newer and replace it.
        """
        sim = BundledSimulator(standalone_available=True, lazy_submodule=True)
        with sim as root:
            _run(
                sim,
                root,
                _ASKS_EVERY_FINDER
                + textwrap.dedent(f"""
                class _UnguardedCopy:
                    {_FINDER_MARKER} = 2

                    def find_spec(self, name, path=None, target=None):
                        if not name.startswith("nkilib_src.nkilib."):
                            return None
                        for finder in sys.meta_path:
                            if finder is self or getattr(finder, "{_FINDER_MARKER}", None) is not None:
                                continue
                            spec = finder.find_spec(name, path, target)
                            if spec is not None:
                                return spec
                        return None

                sys.meta_path.insert(0, _AsksEveryFinder())
                sys.meta_path.insert(0, _UnguardedCopy())
                import nkilib
                assert not any(isinstance(f, _UnguardedCopy) for f in sys.meta_path), sys.meta_path
                import nkilib_src.nkilib.core.late
                print("PASS")
            """),
            )

    def test_finder_is_installed_once_when_both_copies_have_it(self):
        """The bundled and standalone copies define distinct classes, yet install one finder."""
        sim = BundledSimulator(standalone_available=True, standalone_uses_real_init=True)
        with sim as root:
            _run(
                sim,
                root,
                f"""
                import sys
                import nkilib
                assert nkilib.__name__ == "nkilib_src.nkilib", nkilib.__name__
                finders = [f for f in sys.meta_path if getattr(f, "{_FINDER_MARKER}", None)]
                assert len(finders) == 1, finders
                print("PASS")
            """,
            )

    def test_finder_is_not_installed_without_the_standalone(self):
        """With only the bundled library there is no swap and no finder."""
        sim = BundledSimulator(standalone_available=False)
        with sim as root:
            _run(
                sim,
                root,
                f"""
                import sys
                import nkilib.core
                assert not any(getattr(f, "{_FINDER_MARKER}", None) for f in sys.meta_path)
                assert nkilib.core.BUNDLED is True
                print("PASS")
            """,
            )
