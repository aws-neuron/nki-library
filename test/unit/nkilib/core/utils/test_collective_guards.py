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

"""Tests for core/utils/_collective_guards.

Pure Python -- no NKI tracer, no device required.
"""

import types

import pytest
from nkilib_src.nkilib.core.utils import _collective_guards
from nkilib_src.nkilib.core.utils._collective_guards import (
    CROSS_NODE_RING_MAX_BYTES,
    assert_cross_node_ring_supported,
    check_cross_node_ring,
    ranks_per_node_from_env,
)

LIMIT = CROSS_NODE_RING_MAX_BYTES
MSG = "kernel: unsupported configuration."
# Two nodes with 16 ranks each, every fourth rank in each ring: 4 rings of 8 ranks across both nodes.
CROSS_NODE_RINGS = tuple(tuple(range(t, 32, 4)) for t in range(4))
# The same 32 ranks as 8 rings of 4 ranks, each inside one node.
NODE_LOCAL_RINGS = tuple(tuple(range(n * 16 + t, (n + 1) * 16, 4)) for n in range(2) for t in range(4))
ENV_KEYS = ("NKILIB_RANKS_PER_NODE", "LOCAL_WORLD_SIZE", "NEURON_PJRT_PROCESSES_NUM_DEVICES")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _check(nbytes, groups=CROSS_NODE_RINGS, is_nc_v4=True, ranks_per_node=16):
    check_cross_node_ring(nbytes, groups, is_nc_v4, ranks_per_node, MSG)


class TestCheckCrossNodeRing:
    @pytest.mark.parametrize("nbytes", [LIMIT + 4, 2 * LIMIT, 8 * LIMIT])
    def test_rejects_cross_node_above_limit(self, nbytes):
        with pytest.raises(AssertionError, match=r"unsupported configuration"):
            _check(nbytes)

    @pytest.mark.parametrize("nbytes", [4, LIMIT // 2, LIMIT])
    def test_allows_at_or_below_limit(self, nbytes):
        _check(nbytes)

    def test_allows_node_local_rings(self):
        _check(8 * LIMIT, groups=NODE_LOCAL_RINGS)

    def test_allows_pairs(self):
        _check(8 * LIMIT, groups=tuple((r, r + 16) for r in range(16)))

    def test_rejects_ring_with_two_ranks_per_node(self):
        with pytest.raises(AssertionError, match=r"Replica group \(0, 8, 16, 24\)"):
            _check(2 * LIMIT, groups=tuple(tuple(range(t, 32, 8)) for t in range(8)))

    def test_rejects_when_only_one_group_spans_nodes(self):
        with pytest.raises(AssertionError, match=r"Replica group \(8, 12, 16\)"):
            _check(2 * LIMIT, groups=((0, 4), (8, 12, 16)))

    def test_allows_other_targets(self):
        _check(8 * LIMIT, is_nc_v4=False)

    def test_skips_when_ranks_per_node_unknown(self):
        _check(8 * LIMIT, ranks_per_node=None)

    def test_one_node_job(self):
        _check(8 * LIMIT, groups=tuple(tuple(range(t, 16, 4)) for t in range(4)))

    def test_message_names_the_group_and_layout(self):
        with pytest.raises(AssertionError) as err:
            _check(2 * LIMIT)
        msg = str(err.value)
        assert MSG in msg
        assert "Replica group (0, 4, 8, 12, 16, 20, 24, 28), 16 ranks per node" in msg
        assert "NKILIB_RANKS_PER_NODE" in msg


class TestRanksPerNodeFromEnv:
    def test_none_without_env(self):
        assert ranks_per_node_from_env() is None

    def test_explicit_override_wins(self, monkeypatch):
        monkeypatch.setenv("NKILIB_RANKS_PER_NODE", "8")
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "16")
        monkeypatch.setenv("NEURON_PJRT_PROCESSES_NUM_DEVICES", "32,32")
        assert ranks_per_node_from_env() == 8

    def test_torchrun_local_world_size(self, monkeypatch):
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "16")
        monkeypatch.setenv("NEURON_PJRT_PROCESSES_NUM_DEVICES", "32,32")
        assert ranks_per_node_from_env() == 16

    def test_jax_devices_per_process(self, monkeypatch):
        monkeypatch.setenv("NEURON_PJRT_PROCESSES_NUM_DEVICES", "16,16")
        assert ranks_per_node_from_env() == 16

    def test_jax_uneven_processes_are_unknown(self, monkeypatch):
        monkeypatch.setenv("NEURON_PJRT_PROCESSES_NUM_DEVICES", "16,8")
        assert ranks_per_node_from_env() is None

    @pytest.mark.parametrize("val", ["0", "-1", "abc"])
    def test_rejects_bad_override(self, monkeypatch, val):
        monkeypatch.setenv("NKILIB_RANKS_PER_NODE", val)
        with pytest.raises(AssertionError, match=r"NKILIB_RANKS_PER_NODE must be a positive integer"):
            ranks_per_node_from_env()


class TestAssertCrossNodeRingSupported:
    """The kernel entry point reads the trace target and the ranks per node itself."""

    @staticmethod
    def _fake_nisa(monkeypatch, nc_version):
        versions = types.SimpleNamespace(gen3="gen3", gen4="gen4")
        fake = types.SimpleNamespace(nc_version=versions, get_nc_version=lambda: getattr(versions, nc_version))
        monkeypatch.setattr(_collective_guards, "nisa", fake)

    def test_rejects_with_jax_env(self, monkeypatch):
        self._fake_nisa(monkeypatch, "gen4")
        monkeypatch.setenv("NEURON_PJRT_PROCESSES_NUM_DEVICES", "16,16")
        with pytest.raises(AssertionError, match=r"16 ranks per node"):
            assert_cross_node_ring_supported(2 * LIMIT, CROSS_NODE_RINGS, MSG)

    def test_allows_other_targets(self, monkeypatch):
        self._fake_nisa(monkeypatch, "gen3")
        monkeypatch.setenv("NEURON_PJRT_PROCESSES_NUM_DEVICES", "16,16")
        assert_cross_node_ring_supported(8 * LIMIT, CROSS_NODE_RINGS, MSG)

    def test_skips_without_env(self, monkeypatch):
        self._fake_nisa(monkeypatch, "gen4")
        assert_cross_node_ring_supported(8 * LIMIT, CROSS_NODE_RINGS, MSG)
