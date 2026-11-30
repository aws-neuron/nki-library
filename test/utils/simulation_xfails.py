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
"""Fast tests that fail under CPU simulation only (simulator numerical mismatch).

Listed by pytest nodeid. ``apply_xfail_simulation`` (in simulation_setup) marks each
as a non-strict ``xfail`` when the session runs in simulation mode, so they run in the
simulator but are not counted as failures; an XPASS signals the simulator now matches
and the entry can be removed. No effect in any other mode -- hardware runs are
unaffected. Centralised here (rather than as inline ``@pytest.mark.xfail_simulation``
marks) because many of these are generated / coverage-parametrized cases that cannot
carry an inline marker on a single failing parametrization.

Nodeids are relative to the ``test/`` rootdir (they begin ``integration/...``), matching
``item.nodeid`` as pytest collects it.
"""

SIMULATION_XFAIL_REASON: str = "simulator numerical mismatch"

SIMULATION_XFAIL_NODEIDS: frozenset[str] = frozenset()
