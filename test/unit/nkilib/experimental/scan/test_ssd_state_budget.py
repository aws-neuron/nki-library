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

"""Host check that test_ssd_model still covers the ssd_block HBM state path on both LNC 2 cores.

Only that path allocates the per-core state buffer whose shared_hbm allocation raced under LNC 2
(aws-neuron/nki-library#31). Vectors whose states stay resident in SBUF never allocate it, so a
budget or rule change that moved every vector to SBUF would silently drop the regression guard.
Both the head split and the residency rule come from the kernel's own helpers. This host check
cannot see whether ssd_block itself calls _state_fits_in_sbuf; the hardware run of the guard
vectors in test_ssd_model covers the kernel.
"""

from typing import final

import pytest
from nkilib_src.nkilib.core.utils import kernel_helpers
from nkilib_src.nkilib.experimental.scan.ssd_block import _STATE_SBUF_BUDGET_BYTES, _state_fits_in_sbuf
from nkilib_src.nkilib.experimental.scan.ssd_utils import compute_lnc_sharding

# Module import, not class import, so pytest does not collect TestSSDKernel here as well.
from test.integration.nkilib.experimental.scan import test_ssd as ssd_integration_tests

_LNC = 2


_PARAM_NAMES = [name.strip() for name in ssd_integration_tests.TestSSDKernel._ssd_model_test_params.split(",")]
_DISABLING_MARKS = {"skip", "skipif", "xfail"}


def _vector_params(vector) -> dict:
    """Return a plain list vector's or a pytest.param's values keyed by parameter name."""
    return dict(zip(_PARAM_NAMES, getattr(vector, "values", vector), strict=True))


def _is_disabled(vector) -> bool:
    """Whether a pytest.param carries a mark that keeps it from running or failing."""
    return any(mark.name in _DISABLING_MARKS for mark in getattr(vector, "marks", ()))


def _hbm_state_on_every_core(monkeypatch: pytest.MonkeyPatch, nheads: int, headdim: int) -> bool:
    """Whether every LNC 2 core keeps its states in HBM, which is what the race needs.

    Runs the kernel's compute_lnc_sharding once per program id (as test_kernel_helpers.py does
    for get_lnc_shard) and applies the kernel's _state_fits_in_sbuf to each core's head count.
    """
    for prg_id in range(_LNC):
        monkeypatch.setattr(kernel_helpers, "get_program_sharding_info", lambda prg_id=prg_id: (1, _LNC, prg_id))
        heads_per_core, _ = compute_lnc_sharding(nheads)
        if _state_fits_in_sbuf(heads_per_core=heads_per_core, headdim=headdim):
            return False
    return True


@final
class TestSSDStateBudget:
    """test_ssd_model keeps at least one runnable vector on the HBM state path for both LNC 2 cores."""

    def test_model_vectors_cover_hbm_state_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vectors = ssd_integration_tests.TestSSDKernel._ssd_model_test_vectors
        hbm_vectors = []
        for vector in vectors:
            if _is_disabled(vector):
                continue
            params = _vector_params(vector)
            if _hbm_state_on_every_core(monkeypatch=monkeypatch, nheads=params["nheads"], headdim=params["headdim"]):
                hbm_vectors.append(params)
        assert hbm_vectors, (
            "No unskipped test_ssd_model vector keeps state in HBM on both LNC 2 cores "
            f"(_state_fits_in_sbuf is True on some core for every vector; budget {_STATE_SBUF_BUDGET_BYTES} B), "
            "so nothing guards the LNC 2 state-buffer race. Add a vector that takes the HBM path."
        )
