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

"""Build-time guard for the neurotile public API docstrings.

The public contract lives in the docstrings of the live API objects -- the
factories and helpers re-exported in ``neurotile.api.__all__`` and the methods of
the view types ``NDSlice`` / ``BlockStream``. This test discovers that surface by
introspection and gates it so a docstring cannot silently drift from the
implementation:

    1. Every public callable / class has a non-empty docstring (so a newly added
       public API cannot ship undocumented -- the surface is discovered live, not
       from a hand-maintained list).
    2. A callable's first docstring line is a signature whose parameter names +
       order match ``inspect.signature`` (catches a renamed / reordered / added /
       removed parameter -- the only drift mode a restated signature line allows).
    3. Every public contract carries the experimental-warning admonition.
    4. No internal-only strings leak into a public docstring (privacy scrub).
    5. A callable whose implementation can raise ``AssertionError`` documents a
       Raises section (completeness guard).

Pure Python -- importing neurotile and reading ``__doc__`` / signatures runs no
kernel logic and needs no device. The surface is discovered from the live objects,
so adding a documented symbol needs no edit here.
"""

import inspect
import re

import pytest
from nkilib_src.nkilib.experimental import neurotile as nt
from nkilib_src.nkilib.experimental.neurotile.api import BlockStream, NDSlice

from test.utils.pytest_test_metadata import pytest_marks

# The view types the factories return. Documented (their methods carry contracts)
# and importable, but deliberately not in nt.__all__ -- users never construct them.
_VIEW_CLASSES = (NDSlice, BlockStream)

# Callables whose implementation contains ``assert`` statements but which are
# expected NOT to document a Raises section. Keep this empty unless there is a
# deliberate, reviewed reason -- the completeness check exists precisely so a
# method with asserts documents them.
_RAISES_COMPLETENESS_EXEMPT = frozenset()

# Callables that raise AssertionError but dispatch to a private helper (so neither
# a direct ``assert`` nor a ``_validate*`` call appears in the public method's own
# source -- e.g. __getitem__ -> _index_multi, psum_pool -> a module-level grid
# builder). The shallow source scan cannot see through that dispatch, so they are
# listed here explicitly to keep the completeness guard real for them.
_RAISES_COMPLETENESS_KNOWN_RAISING = frozenset(
    {
        "NDSlice.__getitem__",
        "psum_pool",
    }
)

# Public methods (no leading underscore, or __getitem__) on a documented view type
# that are deliberately NOT given a contract docstring. Keyed by class name. Keep
# this empty unless there is a reviewed reason -- a new public method should ship
# documented, and the discovery below turns an undocumented one into a failure.
_PUBLIC_METHOD_DOC_EXEMPT: dict = {}

# Strings that must never appear in a public-facing docstring (internal codenames,
# compiler error codes, internal doc paths, parser-version chatter).
_FORBIDDEN_SUBSTRINGS = (
    "NCC_",
    "NCC_ISCH",
    "NCC_IBIR",
    "Beta 3",
    "doc/working_docs",
    "KaenaCompiler",
)


def _public_methods(cls):
    """Public method names on ``cls``: no leading underscore, plus ``__getitem__``.

    ``__getitem__`` is the one dunder we treat as user-facing (indexing a view).
    Other dunders and inherited base-class noise are excluded.
    """
    return {
        name for name, val in inspect.getmembers(cls, callable) if name == "__getitem__" or not name.startswith("_")
    }


# Discover every documented callable (top-level function or method) from the live
# public surface. Each case is (id_str, sig_name, live_obj):
#   - id_str:   test id, e.g. "tiles" or "NDSlice.load"
#   - sig_name: the name the docstring's first line opens with, e.g. "load"
#   - live_obj: the function object whose inspect.signature we compare against
def _discover_callable_cases():
    cases = []
    for name in nt.__all__:
        obj = getattr(nt, name)
        if inspect.isclass(obj):
            continue  # classes are checked separately (no signature line)
        cases.append((name, name, obj))
    for cls in _VIEW_CLASSES:
        exempt = _PUBLIC_METHOD_DOC_EXEMPT.get(cls.__name__, frozenset())
        for method_name in sorted(_public_methods(cls) - exempt):
            cases.append((f"{cls.__name__}.{method_name}", method_name, getattr(cls, method_name)))
    return sorted(cases, key=lambda c: c[0])


_CALLABLE_CASES = _discover_callable_cases()

# Documented classes (no signature line; class docstring only).
_CLASS_CASES = sorted(_VIEW_CLASSES, key=lambda c: c.__name__)


def _signature_param_names(obj):
    """Parameter names of ``obj`` in declared order, dropping a leading self."""
    params = list(inspect.signature(obj).parameters)
    if params and params[0] == "self":
        params = params[1:]
    return params


def _doc_signature_param_names(name, doc):
    """Parse the first docstring line ``name(a, b=..., *, c) -> R`` -> [a, b, c].

    Splits the top-level argument list on commas, ignoring ``*`` / ``/`` markers
    and the ``-> ReturnType`` suffix, and strips ``: type`` / ``= default`` off
    each entry. Depth tracking keeps commas inside nested ``[...]`` / ``(...)``
    defaults from splitting an argument.
    """
    first_line = doc.strip().splitlines()[0].strip()
    match = re.match(r"^" + re.escape(name) + r"\((.*)\)\s*(->.*)?$", first_line)
    assert match, f"{name}: first docstring line must be a call signature '{name}(...)'; got: {first_line!r}"
    inner = match.group(1)

    params = []
    depth = 0
    current = ""
    for ch in inner:
        if ch in "([{":
            depth += 1
            current += ch
        elif ch in ")]}":
            depth -= 1
            current += ch
        elif ch == "," and depth == 0:
            params.append(current)
            current = ""
        else:
            current += ch
    if current.strip():
        params.append(current)

    names = []
    for raw in params:
        token = raw.strip()
        if not token or token in ("*", "/"):
            continue
        token = token.lstrip("*")  # drop *args / **kwargs markers
        token = token.split(":")[0].split("=")[0].strip()
        if token:
            names.append(token)
    return names


# Validator-helper name fragments. A documented callable that either asserts
# directly OR calls one of these (which assert on its behalf) can raise
# AssertionError, so it must document a Raises section. Matching by name keeps the
# check robust without tracing the full call graph at runtime.
_VALIDATOR_CALL_HINTS = (
    "_validate",  # _validate_tiles_args / _validate_dim / _validate_priority / ...
    "validate_index_key",
    "_check_",
)


def _impl_can_raise(obj):
    """True if the callable can raise AssertionError -- it asserts directly, or it
    calls a known validator helper that asserts on its behalf.

    The first ``assert`` token covers hand-written checks; the validator-name scan
    covers the (common) case where a factory or method delegates its checks to a
    shared ``_validate_*`` helper. Together these catch the regression the
    completeness guard exists for -- a raising path with no documented Raises --
    across both the direct and the delegated styles.
    """
    try:
        src = inspect.getsource(obj)
    except (OSError, TypeError):
        return False
    if re.search(r"^\s*assert\b", src, re.MULTILINE):
        return True
    return any(hint in src for hint in _VALIDATOR_CALL_HINTS)


def _doc_has_raises_section(doc):
    """True if the contract documents a Raises section (our plain-prose form)."""
    return "Raises ``AssertionError``" in doc or "Raises:" in doc


@pytest_marks(["neurotile"])
class TestApiContracts:
    """Each public docstring is present, signature-accurate, warned, and scrubbed."""

    @pytest.mark.fast
    @pytest.mark.parametrize("case", _CALLABLE_CASES, ids=lambda c: c[0])
    def test_contract_is_present(self, case):
        """Every discovered public callable has a non-empty docstring.

        Because the surface is discovered from the live objects, this is also the
        reverse-coverage guard: a newly added public top-level name or view method
        is discovered here and fails until it carries a docstring.
        """
        id_str, _sig_name, live = case
        assert (live.__doc__ or "").strip(), (
            f"{id_str}: no docstring. Every public API must carry its contract "
            "docstring inline on the object (or, with a reviewed reason for a view "
            "method, list it in _PUBLIC_METHOD_DOC_EXEMPT)."
        )

    @pytest.mark.fast
    @pytest.mark.parametrize("case", _CALLABLE_CASES, ids=lambda c: c[0])
    def test_contract_has_experimental_warning(self, case):
        """Every public contract carries the experimental warning admonition."""
        id_str, _sig_name, live = case
        doc = live.__doc__ or ""
        assert "This API is experimental and may change in future releases." in doc, (
            f"{id_str}: missing the experimental warning sentence."
        )
        assert ".. warning::" in doc, f"{id_str}: experimental warning is not a reST '.. warning::' admonition."

    @pytest.mark.fast
    @pytest.mark.parametrize("case", _CALLABLE_CASES, ids=lambda c: c[0])
    def test_doc_signature_matches_live(self, case):
        """Doc's first-line signature params == live signature params (order too)."""
        id_str, sig_name, live = case
        doc_params = _doc_signature_param_names(sig_name, live.__doc__)
        live_params = _signature_param_names(live)
        assert doc_params == live_params, (
            f"{id_str}: doc signature params {doc_params} != live signature "
            f"params {live_params}. Update the first line of the {id_str} docstring."
        )

    @pytest.mark.fast
    @pytest.mark.parametrize("case", _CALLABLE_CASES, ids=lambda c: c[0])
    def test_contract_is_privacy_scrubbed(self, case):
        """No internal codenames / error codes / doc paths in a public contract."""
        id_str, _sig_name, live = case
        doc = live.__doc__ or ""
        for needle in _FORBIDDEN_SUBSTRINGS:
            assert needle not in doc, (
                f"{id_str}: contract contains internal-only string {needle!r}; rephrase for the public docstring."
            )

    @pytest.mark.fast
    @pytest.mark.parametrize("case", _CALLABLE_CASES, ids=lambda c: c[0])
    def test_contract_documents_raises_when_impl_asserts(self, case):
        """A callable whose implementation asserts must document a Raises section.

        This is the completeness guard: it fails if a method that can raise an
        AssertionError has no Raises section in its contract, so a newly added
        assert cannot ship undocumented. It does not match individual asserts to
        bullets (assert messages do not map 1:1 to documented cases); it gates the
        wholesale-missing-Raises regression, which is the one that actually drifts.
        """
        id_str, _sig_name, live = case
        if id_str in _RAISES_COMPLETENESS_EXEMPT:
            pytest.skip(f"{id_str} is an explicit Raises-completeness exemption.")
        if id_str not in _RAISES_COMPLETENESS_KNOWN_RAISING and not _impl_can_raise(live):
            pytest.skip(f"{id_str} implementation cannot raise (no asserts / validators).")
        assert _doc_has_raises_section(live.__doc__ or ""), (
            f"{id_str}: implementation can raise AssertionError (asserts directly or "
            "via a validator) but the contract has no Raises section. Document the "
            "raised conditions in the docstring (plain-prose "
            "'Raises ``AssertionError`` ...' form)."
        )

    @pytest.mark.fast
    @pytest.mark.parametrize("cls", _CLASS_CASES, ids=lambda c: c.__name__)
    def test_class_contract_is_present_and_scrubbed(self, cls):
        """Documented view classes carry a present, warned, privacy-scrubbed docstring."""
        doc = cls.__doc__ or ""
        assert doc.strip(), f"{cls.__name__}: no class docstring."
        assert "This API is experimental and may change in future releases." in doc, (
            f"{cls.__name__}: missing the experimental warning."
        )
        for needle in _FORBIDDEN_SUBSTRINGS:
            assert needle not in doc, (
                f"{cls.__name__}: class contract contains internal-only string "
                f"{needle!r}; rephrase for the public docstring."
            )


@pytest_marks(["neurotile"])
class TestApiSurface:
    """The re-export facade exposes exactly the intended public names."""

    @pytest.mark.fast
    def test_all_names_are_importable(self):
        for name in nt.__all__:
            assert hasattr(nt, name), f"nt.__all__ lists {name!r} but it is not importable."

    @pytest.mark.fast
    @pytest.mark.parametrize("cls", _CLASS_CASES, ids=lambda c: c.__name__)
    def test_view_classes_are_importable_but_not_exported(self, cls):
        """View types (NDSlice / BlockStream) are documented and importable so the
        API docs can render their methods, but they are deliberately NOT in
        ``__all__`` -- users never construct them or write ``nt.NDSlice``; they only
        call methods on instances the factories return."""
        assert hasattr(nt, cls.__name__), (
            f"{cls.__name__} must be importable on the package (autodoc resolves it "
            f"via currentmodule); got no nt.{cls.__name__}."
        )
        assert cls.__name__ not in nt.__all__, (
            f"{cls.__name__} must NOT be in nt.__all__ -- it is an opaque view type, "
            "not part of the nt.* public surface."
        )
