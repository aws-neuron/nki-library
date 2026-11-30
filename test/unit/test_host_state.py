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
"""Unit tests for the host_state.json store and its mutators."""

import json
import os
import random
import socket
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

from test.utils.common_dataclasses import PYTEST_XDIST_WORKER_ENV, Platforms, ResolvedHost
from test.utils.exceptions import FleetEmptyError, IncompatibleDeploymentsError, RequestTooLargeError
from test.utils.host_state import (
    MULTINODE_CORE_THRESHOLD,
    ClaimedMember,
    DeploymentRejection,
    HostGroup,
    HostRecord,
    HostState,
    HostStateStore,
    OwnerHostStateStore,
    is_collective_address,
    temporary_random_seed,
)

pytestmark = pytest.mark.usefixtures("controller_environment")


def _resolved(*aliases: str, num_physical_cores: int = 64) -> list[ResolvedHost]:
    """Build a ResolvedHost list (all TRN2). These are good-to-use hosts — sources
    filter to reachable ones before the store ever sees them. Defaults to 64 cores so
    the hosts are eligible for typical (small) capacity requests."""
    return [ResolvedHost(ssh_host=a, host_type=Platforms.TRN2, num_physical_cores=num_physical_cores) for a in aliases]


def _record(
    alias: str,
    host_type: Platforms = Platforms.TRN2,
    *,
    work_queue_depth: int = 0,
    available: bool = True,
    num_physical_cores: int = 0,
) -> HostRecord:
    """Build a HostRecord — a ResolvedHost (alias/platform/cores) augmented with the store's
    runtime bookkeeping (work_queue_depth, available)."""
    resolved = ResolvedHost(ssh_host=alias, host_type=host_type, num_physical_cores=num_physical_cores)
    return HostRecord(resolved=resolved, work_queue_depth=work_queue_depth, available=available)


def _member(
    alias: str,
    logical_host_id: str,
    rank: int | None,
    *,
    size: int | None = 4,
    num_physical_cores: int = 128,
    work_queue_depth: int = 0,
    available: bool = True,
    host_type: Platforms = Platforms.TRN2,
    addressed: bool = False,
    address: str | None = None,
) -> HostRecord:
    """Build a HostRecord belonging to multi-node deployment ``logical_host_id``; ``addressed`` gives
    it a collective address, and ``address`` records that one instead."""
    resolved = ResolvedHost(
        ssh_host=alias,
        host_type=host_type,
        num_physical_cores=num_physical_cores,
        logical_host_id=logical_host_id,
        logical_host_rank=rank,
        logical_host_size=size,
        collective_address=address if address is not None else f"{alias}.peer" if addressed else None,
    )
    return HostRecord(resolved=resolved, work_queue_depth=work_queue_depth, available=available)


def _deployment(
    name: str,
    *,
    prefix: str | None = None,
    members: int = 4,
    size: int | None = None,
    num_physical_cores: int = 128,
    depths: tuple[int, ...] = (),
    host_type: Platforms = Platforms.TRN2,
) -> list[HostRecord]:
    """The first ``members`` hosts (ranks 0, 1, ...) of deployment ``name``, which has ``size`` hosts
    (default ``members``, so complete). Each has a collective address and is aliased
    ``{prefix}{rank}`` (``prefix`` defaults to ``name`` in lower case); ``depths`` gives their work
    queue depths (default 0)."""
    alias_prefix = name.lower() if prefix is None else prefix
    return [
        _member(
            f"{alias_prefix}{rank}",
            name,
            rank,
            size=members if size is None else size,
            num_physical_cores=num_physical_cores,
            work_queue_depth=depths[rank] if depths else 0,
            host_type=host_type,
            addressed=True,
        )
        for rank in range(members)
    ]


def _unavailable(records: list[HostRecord], *aliases: str) -> list[HostRecord]:
    """``records`` with the hosts named by ``aliases`` marked unavailable."""
    return [replace(rec, available=False) if rec.resolved.ssh_host in aliases else rec for rec in records]


def _state_bytes(store) -> bytes:
    with open(store.state_path, "rb") as f:
        return f.read()


def _depths(store) -> dict[str, int]:
    return {h.resolved.ssh_host: h.work_queue_depth for h in store.read().hosts}


@pytest.fixture
def store():
    # OwnerHostStateStore so these tests can exercise the controller-only mutations
    # (reset/apply_resolved/set_poisoned) alongside the base participant ops it inherits.
    # The controller_environment fixture permits owner construction even under xdist.
    with tempfile.TemporaryDirectory() as d:
        yield OwnerHostStateStore(d)


class TestUpdatePrimitive:
    """The private _update primitive that the named operations are built on."""

    def test_update_creates_and_persists(self, store):
        store._update(lambda s: HostState([_record("h1", Platforms.TRN2)]))
        assert store.read().hosts[0].resolved.ssh_host == "h1"

    def test_update_none_skips_write(self, store):
        store._update(lambda s: HostState([_record("h1", Platforms.TRN2)]))
        store._update(lambda s: None)  # no-op
        assert {h.resolved.ssh_host for h in store.read().hosts} == {"h1"}

    def test_write_is_atomic_no_temp_left(self, store):
        store.initialize(_resolved("h1"))
        d = os.path.dirname(store.state_path)
        assert [f for f in os.listdir(d) if f.endswith(".tmp")] == []


class TestHostStateStore:
    def test_unavailable_count(self, store):
        assert store.unavailable_count() == 0  # no file yet
        store._update(
            lambda s: HostState(
                [
                    _record("a", Platforms.TRN2, available=True),
                    _record("b", Platforms.TRN2, available=False),
                    _record("c", Platforms.TRN2, available=False),
                ]
            )
        )
        assert store.unavailable_count() == 2  # deduplicated by host, available=False only

    def test_unknown_host_type_row_is_dropped(self):
        # A row with an unknown/missing host_type is dropped, not admitted as a
        # typeless host the assignment filter could never match.
        assert HostRecord.from_json({"host_alias": "h1", "host_type": "bogus"}) is None

    def test_missing_host_alias_row_is_dropped(self):
        # A row missing host_alias is dropped (not a KeyError): from_json tolerates a
        # corrupt/partial file so one bad row can't crash every reader.
        assert HostRecord.from_json({"host_type": "trn2"}) is None
        assert HostRecord.from_json({"host_alias": "", "host_type": "trn2"}) is None

    def test_corrupt_row_does_not_break_whole_file_read(self):
        # A file with one malformed row (no host_alias) still reads: the bad row is
        # dropped and the good rows survive.
        state = HostState.from_json({"hosts": [{"host_type": "trn2"}, {"host_alias": "ok", "host_type": "trn2"}]})
        assert [h.resolved.ssh_host for h in state.hosts] == ["ok"]

    def test_reset_removes_file(self, store):
        store.initialize(_resolved("h1"))
        store.reset()
        assert store.read() is None

    def test_is_initialized_ignores_leftover_file(self, store):
        # A fresh store instance pointed at a directory with a leftover
        # host_state.json (e.g. a crashed prior run) must NOT read as initialized:
        # is_initialized tracks our own writes, not file existence.
        store.initialize(_resolved("h1"))  # leaves a file on disk
        fresh = HostStateStore(os.path.dirname(store.state_path))
        assert os.path.exists(fresh.state_path)  # file is there...
        assert fresh.is_initialized() is False  # ...but this instance never wrote it


class TestInitialize:
    def test_adds_missing_hosts_preserving_existing(self, store):
        store._update(lambda s: HostState([_record("h1", Platforms.TRN2, work_queue_depth=3, available=False)]))
        store.initialize(_resolved("h1", "h2"))
        by_alias = {h.resolved.ssh_host: h for h in store.read().hosts}
        # h1 untouched (depth + availability preserved — initialize only adds)
        assert by_alias["h1"].work_queue_depth == 3
        assert by_alias["h1"].available is False
        assert by_alias["h2"].work_queue_depth == 0

    def test_initialize_adds_all_hosts_regardless_of_shuffle(self, store):
        # initialize shuffles the bootstrap list, but membership must be complete and
        # exactly-once no matter the order.
        store.initialize(_resolved("h1", "h2", "h3", "h4"))
        assert sorted(h.resolved.ssh_host for h in store.read().hosts) == ["h1", "h2", "h3", "h4"]

    def test_initialize_randomizes_append_order_across_runs(self):
        # The shuffle exists so the claim tie-break (append order, when equal-size hosts sit
        # at equal load) doesn't deterministically hammer the first-listed host every run.
        # Initialize many independent stores from the SAME input and assert the persisted
        # order isn't always identical. 20 hosts over 15 stores makes a false failure
        # (all-identical by chance) ~15/20! — effectively impossible — so no seeding needed.
        aliases = [f"h{i:02d}" for i in range(20)]
        orders = set()
        with tempfile.TemporaryDirectory() as base:
            for i in range(15):
                store = HostStateStore(os.path.join(base, f"run{i}"))
                store.initialize(_resolved(*aliases))
                persisted = store.read()
                assert persisted is not None, "initialize must persist a state file"
                orders.add(tuple(h.resolved.ssh_host for h in persisted.hosts))
        assert len(orders) > 1, "initialize should randomize host append order across runs"


class TestMultiNodeDeploymentPersistence:
    """The multi-node deployment a probe discovers must survive a round trip through
    host_state.json, so every worker sees which hosts belong together."""

    def _deployed(
        self, alias: str, logical_host_id: str = "us-1", logical_host_rank: int = 2, logical_host_size: int = 4
    ) -> ResolvedHost:
        return ResolvedHost(
            ssh_host=alias,
            host_type=Platforms.TRN2,
            num_physical_cores=64,
            logical_host_id=logical_host_id,
            logical_host_rank=logical_host_rank,
            logical_host_size=logical_host_size,
        )

    def test_round_trips_through_json(self):
        row = HostRecord(resolved=self._deployed("h1")).to_json()
        assert (row["logical_host_id"], row["logical_host_rank"], row["logical_host_size"]) == ("us-1", 2, 4)
        restored = HostRecord.from_json(row)
        assert restored is not None
        assert restored.resolved == self._deployed("h1")

    def test_single_node_row_omits_the_deployment_keys(self):
        # A single-node fleet's rows are byte-identical to before this field existed.
        assert set(HostRecord(resolved=_resolved("h1")[0]).to_json()) == {
            "host_alias",
            "host_type",
            "work_queue_depth",
            "available",
            "num_physical_cores",
        }

    def test_row_written_before_the_field_existed_reads_back_as_unknown(self):
        record = HostRecord.from_json({"host_alias": "h1", "host_type": "trn2", "num_physical_cores": 64})
        assert record is not None
        assert record.resolved.logical_host_id is None
        assert (record.resolved.logical_host_rank, record.resolved.logical_host_size) == (None, None)

    def test_apply_resolved_records_a_newly_discovered_deployment(self, store):
        store._update(lambda s: HostState([_record("h1", Platforms.TRN2, num_physical_cores=64)]))
        store.apply_resolved([self._deployed("h1")])
        resolved = store.read().hosts[0].resolved
        assert (resolved.logical_host_id, resolved.logical_host_rank, resolved.logical_host_size) == ("us-1", 2, 4)

    def test_apply_resolved_keeps_a_known_deployment_when_none_is_reported(self, store):
        # A cycle that resolves the host without deployment info (e.g. a legacy neuron-ls, or a
        # source that never probed it) must not erase what the store already knew.
        store._update(lambda s: HostState([HostRecord(resolved=self._deployed("h1"))]))
        store.apply_resolved(_resolved("h1"))
        resolved = store.read().hosts[0].resolved
        assert (resolved.logical_host_id, resolved.logical_host_rank) == ("us-1", 2)

    def test_apply_resolved_refreshes_a_changed_deployment(self, store):
        store._update(lambda s: HostState([HostRecord(resolved=self._deployed("h1"))]))
        store.apply_resolved([self._deployed("h1", logical_host_id="us-2", logical_host_rank=0, logical_host_size=2)])
        resolved = store.read().hosts[0].resolved
        assert (resolved.logical_host_id, resolved.logical_host_rank, resolved.logical_host_size) == ("us-2", 0, 2)


class TestCollectiveAddressPersistence:
    """The address peers use for collective traffic travels with the host's row, so every worker
    sees it. Both refresh paths treat it like the deployment: a reported address replaces the
    recorded one, and an unreported one leaves it intact."""

    @staticmethod
    def _addressed(alias: str, address: str | None, num_physical_cores: int = 64) -> ResolvedHost:
        return ResolvedHost(alias, Platforms.TRN2, num_physical_cores, collective_address=address)

    def test_round_trips_through_the_state_file(self, store):
        store.apply_resolved([self._addressed("h1", "10.0.0.5")])
        rows = json.loads(Path(store.state_path).read_text())["hosts"]
        assert [row["collective_address"] for row in rows] == ["10.0.0.5"]
        # A separate reader (another worker) gets the record back intact.
        state = HostStateStore(os.path.dirname(store.state_path)).read()
        assert state is not None
        assert [rec.resolved for rec in state.hosts] == [self._addressed("h1", "10.0.0.5")]

    def test_an_unknown_address_is_left_out_of_the_row(self):
        # Rows of hosts without one are unchanged from before the field existed.
        row = HostRecord(resolved=_member("h1", "dep-1", 0).resolved).to_json()
        assert "collective_address" not in row
        restored = HostRecord.from_json(row)
        assert restored is not None
        assert restored.resolved.collective_address is None

    @pytest.mark.parametrize("refresh", ["apply_resolved", "record_probed_hosts"])
    def test_a_reported_address_replaces_the_recorded_one(self, store, refresh):
        # Nothing else differs, so the probe-record path must see the address alone as a change.
        store.apply_resolved([self._addressed("h1", "10.0.0.5")])
        getattr(store, refresh)([self._addressed("h1", "10.0.0.9")])
        assert store.read().hosts[0].resolved == self._addressed("h1", "10.0.0.9")

    @pytest.mark.parametrize("refresh", ["apply_resolved", "record_probed_hosts"])
    def test_an_unreported_address_keeps_the_recorded_one(self, store, refresh):
        # A capacity probe never measures the address, so the refreshed capacity lands beside it.
        store.apply_resolved([self._addressed("h1", "10.0.0.5")])
        getattr(store, refresh)([self._addressed("h1", None, num_physical_cores=128)])
        assert store.read().hosts[0].resolved == self._addressed("h1", "10.0.0.5", num_physical_cores=128)

    @pytest.mark.parametrize("refresh", ["apply_resolved", "record_probed_hosts"])
    def test_an_address_that_cannot_name_a_peer_is_recorded_as_reported(self, store, refresh):
        # The state file keeps what its source reported; only placement judges whether a group can use it.
        store.apply_resolved([self._addressed("h1", "10.0.0.5")])
        getattr(store, refresh)([self._addressed("h1", "10.0.0.5; reboot")])
        assert store.read().hosts[0].resolved == self._addressed("h1", "10.0.0.5; reboot")


class TestCollectiveAddressValidity:
    """Only an IP address literal or a host name (RFC 1123: dot-separated labels of letters, digits and hyphens) can be a
    collective address: nothing else names a peer, and anything else could change the shell command that starts a
    capture."""

    # The longest label a host name may have, and the longest name: three such labels and one of 61 characters.
    _LONGEST_LABEL = "a" * 63
    _LONGEST_NAME = ".".join([_LONGEST_LABEL] * 3 + ["b" * 61])

    @pytest.mark.parametrize(
        "address",
        [
            "10.0.0.1",
            "fd00::1",
            "::ffff:10.0.0.1",
            "node-0.peer",
            "NODE-0",
            "localhost",
            "a",
            "0node.peer",
            f"{_LONGEST_LABEL}.peer",
            _LONGEST_NAME,
        ],
    )
    def test_ip_address_literals_and_host_names_can_be_claimed(self, address):
        assert is_collective_address(address)
        assert ClaimedMember("node-0", 0, 128, address).collective_address == address

    @pytest.mark.parametrize(
        "address",
        [
            "",
            " ",
            "10.0.0.1 ",
            "node 0",
            "node-0\n",
            "node-0\t",
            'node"0',
            "node'0",
            "$(reboot)",
            "node$HOME",
            "node`id`",
            "node\\0",
            "node;0",
            "node&0",
            "node|0",
            "node_0",
            "-node0",
            "node0-",
            ".node0",
            "[fd00::1]",
            "10.0.0.1:61234",
            # An IPv6 zone names an interface of one host, and the address parser accepts any text in it.
            "fe80::1%eth0",
            "fe80::1%$(reboot)",
        ],
    )
    def test_anything_else_is_rejected_when_a_claim_is_frozen(self, address):
        assert not is_collective_address(address)
        with pytest.raises(ValueError, match="which is not an IP address or host name"):
            ClaimedMember("node-0", 0, 128, address)

    @pytest.mark.parametrize(
        "address",
        [
            "node1..cluster",
            "node1.",
            f"{'a' * 64}.peer",
            f"node-0.{'a' * 64}",
            "node-0.-peer",
            "node-0.peer-.cluster",
        ],
        ids=[
            "empty_label",
            "trailing_dot",
            "label_too_long",
            "last_label_too_long",
            "label_starts_with_hyphen",
            "label_ends_with_hyphen",
        ],
    )
    def test_a_name_with_a_label_no_host_name_can_have_is_rejected(self, address):
        """Each label of a host name holds 1 to 63 letters, digits and hyphens, and neither starts nor ends with a
        hyphen."""
        assert not is_collective_address(address)
        with pytest.raises(ValueError, match="which is not an IP address or host name"):
            ClaimedMember("node-0", 0, 128, address)

    def test_a_name_longer_than_a_host_name_can_be_is_rejected(self):
        too_long = self._LONGEST_NAME + "b"

        assert len(too_long) == 254
        assert not is_collective_address(too_long)

    @pytest.mark.parametrize("address", ["node1..cluster", f"{'a' * 64}.peer"], ids=["empty_label", "label_too_long"])
    def test_a_name_whose_resolution_fails_on_its_encoding_is_rejected(self, address):
        """Resolving a name first encodes it, which fails for these with a UnicodeError, a ValueError rather than an
        OSError, so a check that resolved the name could not tell it from a failure of its own."""
        with pytest.raises(UnicodeError):
            socket.getaddrinfo(address, 61234, 0, socket.SOCK_STREAM)
        assert not is_collective_address(address)

    @pytest.mark.parametrize("value", [None, 167772161, b"10.0.0.1"], ids=["none", "int", "bytes"])
    def test_only_text_is_an_address(self, value):
        assert not is_collective_address(value)


class TestApplyResolved:
    def test_resolved_host_is_available_reactivating_an_unavailable_one(self, store):
        # Pure membership: a host present in the resolved (good-to-use) set is available
        # again, even if it was previously marked unavailable; depth is preserved.
        store._update(lambda s: HostState([_record("h1", Platforms.TRN2, work_queue_depth=2, available=False)]))
        store.apply_resolved(_resolved("h1"))
        rec = store.read().hosts[0]
        assert rec.available is True
        assert rec.work_queue_depth == 2  # depth preserved across reactivation

    def test_host_absent_from_resolved_is_marked_unavailable(self, store):
        # The other half of membership: a host NOT in the resolved set goes unavailable
        # (its source dropped it — vanished or no longer reachable). Row + depth kept.
        store._update(lambda s: HostState([_record("h1", Platforms.TRN2, work_queue_depth=2, available=True)]))
        store.apply_resolved(_resolved("h2"))  # h1 absent
        by_alias = {h.resolved.ssh_host: h for h in store.read().hosts}
        assert by_alias["h1"].available is False
        assert by_alias["h1"].work_queue_depth == 2  # row + depth kept for posterity
        assert by_alias["h2"].available is True  # newly added

    def test_three_sets_together(self, store):
        # keep: in both (available, depth kept); gone: only in state (unavailable);
        # new: only in resolved (added fresh).
        store._update(
            lambda s: HostState(
                [
                    _record("keep", Platforms.TRN2, work_queue_depth=3),
                    _record("gone", Platforms.TRN2, work_queue_depth=5),
                ]
            )
        )
        store.apply_resolved(_resolved("keep", "new"))
        by_alias = {h.resolved.ssh_host: h for h in store.read().hosts}
        assert (by_alias["keep"].available, by_alias["keep"].work_queue_depth) == (True, 3)
        assert by_alias["gone"].available is False
        assert (by_alias["new"].available, by_alias["new"].work_queue_depth) == (True, 0)

    def test_empty_resolution_marks_all_unavailable(self, store):
        # A successful empty resolution is a real state (pool scaled to zero), not a
        # failure: applied normally, it marks every existing host unavailable.
        store.initialize(_resolved("h1"))
        store.apply_resolved([])
        assert store.read().hosts[0].available is False

    def test_empty_resolution_then_claim_returns_none_end_to_end(self, store):
        # End-to-end: a scale-to-zero resolution marks every host unavailable, and a
        # subsequent claim then yields None — exactly what HostManager turns into a
        # "no hosts available" / recoverable wait.
        store.initialize(_resolved("h1", "h2"))
        store.apply_resolved([])
        assert store.claim_least_busy(Platforms.TRN2, 1) is None


class TestClaimReleaseMarkUnavailable:
    def test_claim_returns_least_busy_and_increments(self, store):
        store._update(
            lambda s: HostState(
                [
                    _record("busy", Platforms.TRN2, work_queue_depth=5, num_physical_cores=64),
                    _record("idle", Platforms.TRN2, work_queue_depth=0, num_physical_cores=64),
                ]
            )
        )
        claimed = store.claim_least_busy(Platforms.TRN2, 1)
        assert claimed.host_id == "idle"
        # Returned record reflects the post-increment depth, and is persisted.
        assert claimed.primary.work_queue_depth == 1
        assert _depths(store) == {"busy": 5, "idle": 1}

    def test_claim_skips_unavailable_and_wrong_platform(self, store):
        store._update(
            lambda s: HostState(
                [
                    _record("down", Platforms.TRN2, available=False, num_physical_cores=64),
                    _record("other", Platforms.TRN3_A0, num_physical_cores=64),
                ]
            )
        )
        assert store.claim_least_busy(Platforms.TRN2, 1) is None

    def test_release_decrements_to_zero(self, store):
        store._update(lambda s: HostState([_record("h1", Platforms.TRN2, work_queue_depth=1, num_physical_cores=64)]))
        store.release("h1", 1)
        assert store.read().hosts[0].work_queue_depth == 0

    def test_release_at_zero_floors_and_warns(self, store, caplog):
        # Unbalanced release (depth already 0): stays floored at 0 and logs a bug signal.
        store._update(lambda s: HostState([_record("h1", Platforms.TRN2, work_queue_depth=0, num_physical_cores=64)]))
        with caplog.at_level("WARNING"):
            store.release("h1", 1)
        assert store.read().hosts[0].work_queue_depth == 0
        assert any("unbalanced release" in r.message for r in caplog.records)

    def test_mark_unavailable_keeps_row(self, store):
        store.initialize(_resolved("h1"))
        store.mark_unavailable("h1")
        rec = store.read().hosts[0]
        assert rec.resolved.ssh_host == "h1"
        assert rec.available is False

    def test_marked_unavailable_host_is_reactivated_when_resolved_again(self, store):
        # The store contract: a worker marks a host unavailable, and a later resolution
        # that includes it (a source confirmed it reachable again) brings it back and
        # makes it claimable.
        store.initialize(_resolved("h1"))
        store.mark_unavailable("h1")
        assert store.claim_least_busy(Platforms.TRN2, 1) is None  # out of the pool while down
        store.apply_resolved(_resolved("h1"))  # good-to-use again
        rec = store.read().hosts[0]
        assert rec.available is True
        assert store.claim_least_busy(Platforms.TRN2, 1).host_id == "h1"

    def test_host_aliases_for_platform(self, store):
        store._update(
            lambda s: HostState([_record("a", Platforms.TRN2, available=False), _record("b", Platforms.TRN3_A0)])
        )
        # Includes unavailable hosts; filtered by platform.
        assert store.host_aliases_for(Platforms.TRN2) == ["a"]
        assert store.host_aliases_for(Platforms.TRN3_A0) == ["b"]


class TestHostUnitInterface:
    """HostRecord and HostGroup expose the same HostUnit interface over their members."""

    def test_snapshot_is_detached(self):
        group = HostGroup(members=(_member("m0", "L", 0), _member("m1", "L", 1)))
        copy = group.snapshot()
        group.members[0].work_queue_depth = 4
        assert [rec.work_queue_depth for rec in copy] == [0, 0]


class TestMultiNodeClaim:
    """Above MULTINODE_CORE_THRESHOLD a multi-node deployment is claimed as one HostGroup and
    every member is charged the full request; at or below it, members are claimed individually."""

    # 256 logical ranks at LNC2: 64 ranks on each host of a 4 x 128-core deployment, every core of it.
    FULL = 512
    LNC = 2

    def _claim_full(self, store, exclude: set[str] | None = None):
        return store.claim_least_busy(Platforms.TRN2, self.FULL, exclude=exclude, lnc_config=self.LNC)

    def test_at_threshold_members_are_claimed_individually(self, store):
        # Two unaddressed hosts of a four-host deployment: unusable as a group, claimable one by one.
        store._update(lambda s: HostState([_member("m0", "L", 0), _member("m1", "L", 1, work_queue_depth=10)]))
        claimed = store.claim_least_busy(Platforms.TRN2, MULTINODE_CORE_THRESHOLD)
        assert isinstance(claimed, HostRecord)
        assert claimed.host_id == "m0"
        assert _depths(store) == {"m0": MULTINODE_CORE_THRESHOLD, "m1": 10}

    def test_above_threshold_claims_the_group_and_charges_every_member(self, store):
        store._update(
            lambda s: HostState([_record("single", num_physical_cores=128), *reversed(_deployment("L", prefix="m"))])
        )
        claimed = self._claim_full(store)
        assert isinstance(claimed, HostGroup)
        assert claimed.member_ids == ("m0", "m1", "m2", "m3")  # ordered by rank, not by row order
        assert [rec.work_queue_depth for rec in claimed] == [self.FULL] * 4
        assert _depths(store) == {"single": 0, "m0": self.FULL, "m1": self.FULL, "m2": self.FULL, "m3": self.FULL}

    @staticmethod
    def _mixed_pool() -> HostState:
        return HostState(
            [
                *_deployment("A"),
                *_unavailable(_deployment("B"), "b1"),
                _record("big", num_physical_cores=1024),
                _record("small", num_physical_cores=64),
            ]
        )

    def test_eligible_host_aliases_lists_one_id_per_eligible_unit_above_threshold(self, store):
        store._update(lambda s: self._mixed_pool())
        assert store.eligible_host_aliases(Platforms.TRN2, self.FULL, lnc_config=self.LNC) == {"a0", "big"}

    def test_eligible_host_aliases_lists_members_individually_at_threshold(self, store):
        store._update(lambda s: self._mixed_pool())
        assert store.eligible_host_aliases(Platforms.TRN2, MULTINODE_CORE_THRESHOLD) == {
            "a0",
            "a1",
            "a2",
            "a3",
            "b0",
            "b2",
            "b3",
            "big",
        }

    def test_release_via_non_primary_member_unreserves_every_member(self, store, caplog):
        store._update(lambda s: HostState(_deployment("L", prefix="m")))
        self._claim_full(store)
        with caplog.at_level("WARNING"):
            store.release("m1", self.FULL)
        assert _depths(store) == {"m0": 0, "m1": 0, "m2": 0, "m3": 0}
        assert not any("unbalanced release" in r.message for r in caplog.records)

    def test_above_threshold_members_are_not_offered_individually(self, store):
        # Each 1024-core host could take the request alone, but above the threshold it is offered only
        # as part of its deployment, which the request would use only partly.
        store._update(lambda s: HostState(_deployment("L", prefix="m", num_physical_cores=1024)))
        before = _state_bytes(store)
        assert store.eligible_host_aliases(Platforms.TRN2, self.FULL, lnc_config=self.LNC) == set()
        with pytest.raises(IncompatibleDeploymentsError, match="whole hosts"):
            self._claim_full(store)
        assert _state_bytes(store) == before

    def test_large_single_host_competes_with_groups_and_releases_alone(self, store):
        # big scores 512/1024=0.5, the idle 4 x 128-core deployment 512/128=4.0.
        store._update(lambda s: HostState([_record("big", num_physical_cores=1024), *_deployment("L", prefix="m")]))
        claimed = self._claim_full(store)
        assert isinstance(claimed, HostRecord)
        assert claimed.host_id == "big"
        assert claimed.member_ids == ("big",)
        assert _depths(store) == {"big": self.FULL, "m0": 0, "m1": 0, "m2": 0, "m3": 0}
        store.release("big", self.FULL)
        assert _depths(store) == {"big": 0, "m0": 0, "m1": 0, "m2": 0, "m3": 0}

    @pytest.mark.parametrize("with_member_ids", [True, False], ids=["member_ids", "rederived"])
    def test_individual_and_group_claims_on_one_deployment_balance(self, store, caplog, with_member_ids):
        store._update(lambda s: HostState(_deployment("L", prefix="m")))
        single = store.claim_least_busy(Platforms.TRN2, 64)
        group = self._claim_full(store)
        assert isinstance(single, HostRecord) and single.host_id == "m0"
        assert isinstance(group, HostGroup) and group.host_id == "m0"
        assert _depths(store) == {"m0": 64 + self.FULL, "m1": self.FULL, "m2": self.FULL, "m3": self.FULL}
        with caplog.at_level("WARNING"):
            store.release("m0", 64)
            store.release(group.host_id, self.FULL, member_ids=group.member_ids if with_member_ids else None)
        assert _depths(store) == {"m0": 0, "m1": 0, "m2": 0, "m3": 0}
        assert not any("unbalanced release" in r.message for r in caplog.records)

    def test_release_with_member_ids_survives_deployment_id_change(self, store):
        store._update(lambda s: HostState(_deployment("L", prefix="m")))
        claimed = self._claim_full(store)

        def _move_m1(state: HostState) -> HostState:
            for rec in state.hosts:
                if rec.resolved.ssh_host == "m1":
                    rec.resolved = replace(rec.resolved, logical_host_id="OTHER")
            return state

        store._update(_move_m1)
        store.release(claimed.host_id, self.FULL, member_ids=claimed.member_ids)
        assert _depths(store) == {"m0": 0, "m1": 0, "m2": 0, "m3": 0}

    def test_release_with_host_id_outside_member_ids_logs_and_releases_members(self, store, caplog):
        store._update(
            lambda s: HostState([_member("m0", "L", 0, work_queue_depth=5), _member("m1", "L", 1, work_queue_depth=5)])
        )
        with caplog.at_level("ERROR"):
            store.release("m0", 5, member_ids=("m1",))
        assert _depths(store) == {"m0": 5, "m1": 0}
        assert any(r.levelname == "ERROR" and "m0" in r.getMessage() for r in caplog.records)

    def test_rederive_release_of_unknown_host_warns(self, store, caplog):
        store._update(lambda s: HostState([_record("h0", num_physical_cores=64, work_queue_depth=3)]))
        with caplog.at_level("WARNING"):
            store.release("nope", 1)
        assert _depths(store) == {"h0": 3}
        assert any(r.levelname == "WARNING" and "nope" in r.getMessage() for r in caplog.records)

    def test_release_with_member_ids_skips_and_warns_on_missing_rows(self, store, caplog):
        store._update(lambda s: HostState([_member("m0", "L", 0, work_queue_depth=5)]))
        with caplog.at_level("WARNING"):
            store.release("m0", 5, member_ids=("m0", "gone"))
        assert _depths(store) == {"m0": 0}
        assert any(r.levelname == "WARNING" and "gone" in r.getMessage() for r in caplog.records)

    def test_release_with_no_matching_member_rows_writes_nothing(self, store, caplog):
        store._update(
            lambda s: HostState([_member("m0", "L", 0, work_queue_depth=5), _record("h0", work_queue_depth=3)])
        )
        before = os.stat(store.state_path)
        with open(store.state_path, "rb") as f:
            content_before = f.read()
        with caplog.at_level("WARNING"):
            store.release("x", 1, member_ids=("x", "y"))
        after = os.stat(store.state_path)
        with open(store.state_path, "rb") as f:
            assert f.read() == content_before
        assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
        assert _depths(store) == {"m0": 5, "h0": 3}
        assert any(
            r.levelname == "WARNING" and "'x'" in r.getMessage() and "'y'" in r.getMessage() for r in caplog.records
        )

    @pytest.mark.parametrize(
        ("ranks", "sizes"),
        [
            pytest.param((0, 1, 1, 3), (4, 4, 4, 4), id="duplicate_rank"),
            pytest.param((0, 1, 2, None), (4, 4, 4, 4), id="unreported_rank"),
            pytest.param((0, 1, 2, 4), (4, 4, 4, 4), id="rank_beyond_size"),
            pytest.param((0, 1, 2, 3), (4, 4, 4, 8), id="sizes_disagree"),
            pytest.param((0, 1, 2, 3), (None, None, None, None), id="unreported_size"),
        ],
    )
    def test_members_without_distinct_ranks_of_one_size_are_rejected(self, store, ranks, sizes):
        hosts = [
            _member(f"m{index}", "L", rank, size=size, addressed=True)
            for index, (rank, size) in enumerate(zip(ranks, sizes, strict=True))
        ]
        store._update(lambda s: HostState(hosts))
        before = _state_bytes(store)
        assert store.eligible_host_aliases(Platforms.TRN2, self.FULL, lnc_config=self.LNC) == set()
        message = store.explain_unclaimable(Platforms.TRN2, self.FULL, lnc_config=self.LNC)
        assert "1 whose hosts do not report distinct ranks of one deployment size" in message
        with pytest.raises(IncompatibleDeploymentsError, match="distinct ranks") as exc:
            self._claim_full(store)
        assert set(exc.value.reasons) == {"L"}
        assert _state_bytes(store) == before

    @pytest.mark.parametrize(
        ("num_physical_cores", "needed"),
        [
            pytest.param(128, 256, id="64_of_each_128_core_host"),
            pytest.param(256, 512, id="128_of_each_256_core_host"),
        ],
    )
    def test_request_using_part_of_each_host_is_rejected(self, store, num_physical_cores, needed):
        store._update(lambda s: HostState(_deployment("L", prefix="m", num_physical_cores=num_physical_cores)))
        assert store.eligible_host_aliases(Platforms.TRN2, needed, lnc_config=self.LNC) == set()
        message = store.explain_unclaimable(Platforms.TRN2, needed, lnc_config=self.LNC)
        assert f"1 whose hosts have more than their {needed // 4}-core share" in message
        with pytest.raises(IncompatibleDeploymentsError, match="whole hosts"):
            store.claim_least_busy(Platforms.TRN2, needed, lnc_config=self.LNC)
        assert set(_depths(store).values()) == {0}

    def test_deployment_missing_a_collective_address_is_rejected(self, store):
        store._update(lambda s: HostState([*_deployment("L", prefix="m", members=3, size=4), _member("m3", "L", 3)]))
        assert store.eligible_host_aliases(Platforms.TRN2, self.FULL, lnc_config=self.LNC) == set()
        message = store.explain_unclaimable(Platforms.TRN2, self.FULL, lnc_config=self.LNC)
        assert "1 with a host whose collective address is unknown" in message
        with pytest.raises(IncompatibleDeploymentsError) as exc:
            self._claim_full(store)
        assert "no collective address is recorded for m3" in exc.value.reasons["L"]
        assert set(_depths(store).values()) == {0}

    @pytest.mark.parametrize("address", ["10.0.0.4; reboot", "node 3", '"$(hostname)"', "m3..peer", f"{'m' * 64}.peer"])
    def test_deployment_with_an_address_that_cannot_name_a_peer_is_rejected_naming_it(self, store, address):
        """A recorded address that is neither an IP address nor a host name is a confirmed incompatibility like a
        missing one, named with its value, so it fails the request before it could reach a capture's shell."""
        bad = _member("m3", "L", 3, address=address)
        store._update(lambda s: HostState([*_deployment("L", prefix="m", members=3, size=4), bad]))
        assert store.eligible_host_aliases(Platforms.TRN2, self.FULL, lnc_config=self.LNC) == set()
        message = store.explain_unclaimable(Platforms.TRN2, self.FULL, lnc_config=self.LNC)
        assert "1 with a host whose collective address is not an IP address or host name" in message
        with pytest.raises(IncompatibleDeploymentsError) as exc:
            self._claim_full(store)
        assert exc.value.reasons == {
            "L": f"the collective address recorded for m3 ({address!r}) is not an IP address or host name"
        }
        assert set(_depths(store).values()) == {0}

    @pytest.mark.parametrize("hosts_in_deployment", [2, 8])
    def test_deployment_of_an_unsupported_size_is_rejected(self, store, hosts_in_deployment):
        store._update(lambda s: HostState(_deployment("L", prefix="m", members=hosts_in_deployment)))
        needed = 128 * hosts_in_deployment  # every core of every host
        assert store.eligible_host_aliases(Platforms.TRN2, needed, lnc_config=self.LNC) == set()
        message = store.explain_unclaimable(Platforms.TRN2, needed, lnc_config=self.LNC)
        assert "1 of an unsupported size (multi-node execution needs 4 hosts)" in message
        with pytest.raises(IncompatibleDeploymentsError, match=f"it has {hosts_in_deployment} hosts"):
            store.claim_least_busy(Platforms.TRN2, needed, lnc_config=self.LNC)
        assert set(_depths(store).values()) == {0}

    def test_group_request_at_another_lnc_is_rejected(self, store):
        store._update(lambda s: HostState(_deployment("L", prefix="m")))
        assert store.eligible_host_aliases(Platforms.TRN2, self.FULL, lnc_config=1) == set()
        message = store.explain_unclaimable(Platforms.TRN2, self.FULL, lnc_config=1)
        assert "1 needing lnc_config=2 for multi-node execution" in message
        with pytest.raises(IncompatibleDeploymentsError, match="lnc_config=2"):
            store.claim_least_busy(Platforms.TRN2, self.FULL, lnc_config=1)
        assert set(_depths(store).values()) == {0}

    def test_explain_unclaimable_names_every_group_rejection(self, store):
        store._update(
            lambda s: HostState(
                [
                    *_deployment("I", members=3, size=4),
                    *[_member(f"r{index}", "R", rank, addressed=True) for index, rank in enumerate((0, 1, 1, 3))],
                    *_deployment("U", members=2),
                    *_deployment("A", members=3, size=4),
                    _member("a3", "A", 3),
                    *_deployment("V", members=3, size=4),
                    _member("v3", "V", 3, address="v3 peer"),
                    *_deployment("P", num_physical_cores=256),
                ]
            )
        )
        message = store.explain_unclaimable(Platforms.TRN2, self.FULL, lnc_config=self.LNC)
        assert "of 6 matching candidates" in message
        for reason in (
            "1 incomplete (3 of 4 hosts in the pool)",
            "1 whose hosts do not report distinct ranks of one deployment size",
            "1 of an unsupported size (multi-node execution needs 4 hosts)",
            "1 with a host whose collective address is unknown",
            "1 with a host whose collective address is not an IP address or host name",
            "1 whose hosts have more than their 128-core share (multi-node execution uses whole hosts)",
        ):
            assert reason in message
        assert "reason unknown" not in message

    @pytest.mark.parametrize(
        ("hosts", "winner"),
        [
            # Post-placement loads are (depth + 512) / 128 per host. A: 6.34, 4, 4, 4 -> mean 4.59; B: 4.78 each.
            pytest.param(
                [*_deployment("B", depths=(100, 100, 100, 100)), *_deployment("A", depths=(300, 0, 0, 0))],
                "a0",
                id="max_or_first_member_would_pick_B",
            ),
            # A: 7.91, 4, 4, 4 -> mean 4.98; B: 4.78 each.
            pytest.param(
                [*_deployment("B", depths=(100, 100, 100, 100)), *_deployment("A", depths=(500, 0, 0, 0))],
                "b0",
                id="min_would_pick_A",
            ),
            # The single host scores (4608 + 512) / 1024 = 5.0; the idle deployment 4.0 per host, 16.0 summed.
            pytest.param(
                [_record("single", num_physical_cores=1024, work_queue_depth=4608), *_deployment("G")],
                "g0",
                id="sum_would_pick_the_single_host",
            ),
        ],
    )
    def test_group_ranked_by_mean_member_load(self, store, hosts, winner):
        store._update(lambda s: HostState(hosts))
        before = _depths(store)
        claimed = self._claim_full(store)
        assert claimed.host_id == winner
        charged = {alias: depth - before[alias] for alias, depth in _depths(store).items() if depth != before[alias]}
        assert charged == dict.fromkeys(claimed.member_ids, self.FULL)

    def test_group_with_any_excluded_member_is_deprioritized(self, store):
        store._update(lambda s: HostState([*_deployment("A"), *_deployment("B", depths=(50, 50, 50, 50))]))
        assert self._claim_full(store, exclude={"a1"}).host_id == "b0"

    def test_every_group_excluded_falls_back_to_full_eligible_set(self, store):
        store._update(lambda s: HostState([*_deployment("B", depths=(50, 50, 50, 50)), *_deployment("A")]))
        claimed = self._claim_full(store, exclude={"a1", "b0"})
        assert claimed.host_id == "a0"
        assert _depths(store) == {
            **dict.fromkeys(("a0", "a1", "a2", "a3"), self.FULL),
            **dict.fromkeys(("b0", "b1", "b2", "b3"), 50),
        }

    def test_group_with_unavailable_member_is_not_claimable(self, store):
        # A busy deployment is not an unsuitable one: the claim comes back empty rather than failing.
        store._update(lambda s: HostState(_unavailable(_deployment("L", prefix="m"), "m1")))
        assert self._claim_full(store) is None

    # 512 is the only request that uses every core of a 4 x 128-core deployment: 520 is the next
    # request whose ranks split over 4 hosts, 504 the previous one.
    @pytest.mark.parametrize(
        ("needed", "reason"),
        [(512, None), (520, "fewer than the 520 needed"), (504, "whole hosts")],
        ids=["exact_total", "next_split_over", "previous_split_under"],
    )
    def test_group_serves_only_the_request_that_uses_every_core(self, store, needed, reason):
        store._update(lambda s: HostState(_deployment("L", prefix="m")))
        if reason is None:
            claimed = store.claim_least_busy(Platforms.TRN2, needed, lnc_config=self.LNC)
            assert claimed is not None and claimed.host_id == "m0"
            assert _depths(store) == {"m0": needed, "m1": needed, "m2": needed, "m3": needed}
        else:
            with pytest.raises(IncompatibleDeploymentsError, match=reason):
                store.claim_least_busy(Platforms.TRN2, needed, lnc_config=self.LNC)
            assert set(_depths(store).values()) == {0}

    def test_explain_unclaimable_reports_group_capacity(self, store):
        store._update(lambda s: HostState(_deployment("L", prefix="m")))
        message = store.explain_unclaimable(Platforms.TRN2, 1024, lnc_config=self.LNC)
        assert "1 too small (largest available 512 cores)" in message

    @staticmethod
    def _mixed_platform_group(*, available: bool = True) -> HostState:
        return HostState(
            [
                _member("t2", "M", 0),
                _member("t3", "M", 1, host_type=Platforms.TRN3_A0, available=available),
            ]
        )

    def test_mixed_platform_group_does_not_block_other_platforms(self, store):
        store._update(lambda s: self._mixed_platform_group())
        assert store.claim_least_busy(Platforms.TRN1, self.FULL, lnc_config=self.LNC) is None

    def test_mixed_platform_group_raises_through_claim(self, store):
        store._update(lambda s: self._mixed_platform_group())
        with pytest.raises(ValueError, match="mixes platforms"):
            self._claim_full(store)
        assert store.claim_least_busy(Platforms.TRN2, 64).host_id == "t2"

    def test_mixed_platform_group_raises_even_with_unavailable_member(self, store):
        store._update(lambda s: self._mixed_platform_group(available=False))
        with pytest.raises(ValueError, match="mixes platforms"):
            self._claim_full(store)

    def test_explain_unclaimable_tolerates_unavailable_mixed_group(self, store):
        store._update(lambda s: self._mixed_platform_group(available=False))
        assert "1 unavailable" in store.explain_unclaimable(Platforms.TRN2, 300)

    @staticmethod
    def _zero_core_member_group() -> HostState:
        return HostState(
            [
                _member(f"z{rank}", "Z", rank, num_physical_cores=0 if rank == 1 else 128, addressed=True)
                for rank in range(4)
            ]
        )

    def test_group_with_zero_core_member_is_not_claimable(self, store):
        store._update(lambda s: self._zero_core_member_group())
        assert self._claim_full(store) is None
        store._update(lambda s: replace(s, hosts=[*s.hosts, *_deployment("H")]))
        assert self._claim_full(store).host_id == "h0"

    def test_explain_unclaimable_counts_zero_core_member_group_reports_unknown_capacity(self, store):
        store._update(lambda s: self._zero_core_member_group())
        message = store.explain_unclaimable(Platforms.TRN2, self.FULL, lnc_config=self.LNC)
        assert "1 with unknown capacity" in message
        assert "too small" not in message

    def test_reset_clears_incomplete_warning_memory(self, store, caplog):
        def _pool(s: HostState | None = None) -> HostState:
            return HostState(_deployment("L", prefix="m", members=3, size=4))

        def _warnings() -> int:
            return sum(1 for r in caplog.records if r.levelname == "WARNING" and "members in the pool" in r.message)

        with caplog.at_level("WARNING"):
            store._update(_pool)
            assert self._claim_full(store) is None
            assert _warnings() == 1
            store.reset()
            store._update(_pool)
            assert self._claim_full(store) is None
            assert _warnings() == 2

    def test_incomplete_group_warns_once_per_membership(self, store, caplog):
        def _warnings() -> int:
            return sum(1 for r in caplog.records if r.levelname == "WARNING" and "members in the pool" in r.message)

        def _join(rank: int) -> None:
            store._update(lambda s: replace(s, hosts=[*s.hosts, *_deployment("L", prefix="m")[rank : rank + 1]]))

        store._update(lambda s: HostState(_deployment("L", prefix="m", members=2, size=4)))
        with caplog.at_level("WARNING"):
            for _ in range(2):
                assert self._claim_full(store) is None
            assert any(r.levelname == "WARNING" and "has 2 of 4 members" in r.message for r in caplog.records)
            assert _warnings() == 1
            _join(2)
            for _ in range(2):
                assert self._claim_full(store) is None
            assert _warnings() == 2
            _join(3)
            claimed = self._claim_full(store)
            assert claimed is not None and claimed.member_ids == ("m0", "m1", "m2", "m3")
            assert _warnings() == 2


class TestNeverClaim:
    """``never_claim`` rules units out for one request. Unlike the soft ``exclude``, a unit with any
    member in it is never returned, even when it is the best pick or the only unit left."""

    @staticmethod
    def _idle_a_busy_b() -> HostState:
        return HostState(
            [
                _record("a", num_physical_cores=64),
                _record("b", work_queue_depth=5, num_physical_cores=64),
            ]
        )

    def test_ruled_out_unit_is_skipped_even_when_preferred(self, store):
        store._update(lambda s: self._idle_a_busy_b())
        claimed = store.claim_least_busy(Platforms.TRN2, 1, never_claim={"a"})
        assert claimed.host_id == "b"
        assert _depths(store) == {"a": 0, "b": 6}

    def test_busy_fallback_never_returns_a_ruled_out_unit(self, store):
        # b is tried-and-busy and the only unit not ruled out, so the pick falls back to the
        # eligible set; the idle, ruled-out a must not come back through that fallback.
        store._update(lambda s: self._idle_a_busy_b())
        claimed = store.claim_least_busy(Platforms.TRN2, 1, exclude={"b"}, never_claim={"a"})
        assert claimed.host_id == "b"
        assert _depths(store) == {"a": 0, "b": 6}

    def test_all_eligible_ruled_out_returns_none_without_reserving(self, store):
        store._update(lambda s: self._idle_a_busy_b())
        before = os.stat(store.state_path)
        assert store.claim_least_busy(Platforms.TRN2, 1, never_claim={"a", "b"}) is None
        after = os.stat(store.state_path)
        assert _depths(store) == {"a": 0, "b": 5}
        assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)

    def test_group_with_any_ruled_out_member_is_skipped(self, store):
        needed = TestMultiNodeClaim.FULL
        store._update(lambda s: HostState([*_deployment("A"), *_deployment("B", depths=(50, 50, 50, 50))]))
        claimed = store.claim_least_busy(Platforms.TRN2, needed, lnc_config=TestMultiNodeClaim.LNC, never_claim={"a1"})
        assert claimed.host_id == "b0"
        assert _depths(store) == {
            **dict.fromkeys(("a0", "a1", "a2", "a3"), 0),
            **dict.fromkeys(("b0", "b1", "b2", "b3"), 50 + needed),
        }


class TestHostAliasesThatMayServe:
    """The units that may serve a request once the facts that can change do: whatever their availability, with a
    capacity not probed yet, or as a deployment whose missing hosts may still join. A unit whose recorded facts rule it
    out stays out."""

    def test_an_unavailable_host_large_enough_may_serve(self, store):
        store._update(
            lambda s: HostState(
                [
                    _record("a", num_physical_cores=64, available=False),
                    _record("b", num_physical_cores=64),
                    _record("other", Platforms.TRN1, num_physical_cores=64),
                ]
            )
        )
        assert store.eligible_host_aliases(Platforms.TRN2, 64) == {"b"}
        assert store.host_aliases_that_may_serve(Platforms.TRN2, 64) == {"a", "b"}

    def test_a_host_too_small_never_serves_whatever_its_availability(self, store):
        store._update(
            lambda s: HostState(
                [_record("a", num_physical_cores=32, available=False), _record("b", num_physical_cores=32)]
            )
        )
        assert store.host_aliases_that_may_serve(Platforms.TRN2, 64) == set()

    def test_a_host_whose_capacity_is_not_probed_yet_may_serve(self, store):
        store._update(lambda s: HostState([_record("unprobed")]))
        assert store.eligible_host_aliases(Platforms.TRN2, 64) == set()
        assert store.host_aliases_that_may_serve(Platforms.TRN2, 64) == {"unprobed"}

    def test_a_deployment_still_missing_hosts_may_serve(self, store):
        store._update(lambda s: HostState(_deployment("L", prefix="m", members=3, size=4)))
        assert store.host_aliases_that_may_serve(Platforms.TRN2, 512, lnc_config=2) == {"m0"}

    def test_a_deployment_rejected_as_it_is_recorded_does_not_serve(self, store):
        store._update(lambda s: HostState(_deployment("A")))
        claimed = store.claim_least_busy(Platforms.TRN2, 512, lnc_config=2)
        store.release(claimed.host_id, 512, member_ids=claimed.member_ids)
        store.mark_unavailable("a1")
        rejected = {claimed.host_id: DeploymentRejection(claimed.claimed_deployment().fingerprint, "a2 is too small")}

        assert store.host_aliases_that_may_serve(Platforms.TRN2, 512, lnc_config=2) == {"a0"}
        assert (
            store.host_aliases_that_may_serve(Platforms.TRN2, 512, lnc_config=2, rejected_deployments=rejected) == set()
        )

    def test_nothing_may_serve_on_an_under_capacity_platform(self, store):
        store._update(lambda s: HostState([_record("a", num_physical_cores=64)], under_capacity={Platforms.TRN2}))
        assert store.host_aliases_that_may_serve(Platforms.TRN2, 64) == set()


class TestMultiNodeRankSplit:
    """A deployment serves a request only if its logical ranks (physical cores / lnc_config) split
    evenly across its hosts and every host fits its share; the full physical request is still
    charged to every member."""

    @pytest.mark.parametrize("pooled", [2, 3])
    def test_incomplete_deployment_waits_instead_of_failing(self, store, pooled):
        # Its missing hosts may still join the pool, so the claim comes back empty rather than failing.
        store._update(lambda s: HostState(_deployment("L", prefix="m", members=pooled, size=4)))
        before = _state_bytes(store)
        assert store.claim_least_busy(Platforms.TRN2, 512, lnc_config=2) is None
        assert _state_bytes(store) == before
        assert store.eligible_host_aliases(Platforms.TRN2, 512, lnc_config=2) == set()
        message = store.explain_unclaimable(Platforms.TRN2, 512, lnc_config=2)
        assert f"1 incomplete ({pooled} of 4 hosts in the pool)" in message
        assert "reason unknown" not in message

    def test_full_homogeneous_deployment_is_claimed(self, store):
        store._update(lambda s: HostState(_deployment("L", prefix="m")))
        assert store.eligible_host_aliases(Platforms.TRN2, 512, lnc_config=2) == {"m0"}
        claimed = store.claim_least_busy(Platforms.TRN2, 512, lnc_config=2)
        assert isinstance(claimed, HostGroup)
        assert claimed.member_ids == ("m0", "m1", "m2", "m3")
        assert _depths(store) == {"m0": 512, "m1": 512, "m2": 512, "m3": 512}

    def test_even_physical_split_with_uneven_logical_ranks_is_rejected(self, store):
        # 508 physical / LNC2 = 254 ranks: the physical count divides over 4 hosts, the ranks do not.
        store._update(lambda s: HostState(_deployment("L", prefix="m")))
        assert store.eligible_host_aliases(Platforms.TRN2, 508, lnc_config=2) == set()
        message = store.explain_unclaimable(Platforms.TRN2, 508, lnc_config=2)
        assert "1 whose 4 hosts cannot evenly split 254 logical ranks" in message
        with pytest.raises(IncompatibleDeploymentsError, match="cannot evenly split 254 logical ranks"):
            store.claim_least_busy(Platforms.TRN2, 508, lnc_config=2)
        assert _depths(store) == {"m0": 0, "m1": 0, "m2": 0, "m3": 0}

    def test_member_below_its_share_is_rejected_despite_sufficient_aggregate(self, store):
        # 3 x 256 + 64 = 832 pooled cores cover 512, but each host must host 128.
        store._update(
            lambda s: HostState(
                [
                    _member(f"m{rank}", "L", rank, num_physical_cores=64 if rank == 3 else 256, addressed=True)
                    for rank in range(4)
                ]
            )
        )
        before = _state_bytes(store)
        with pytest.raises(IncompatibleDeploymentsError, match="below their 128-core share: m3"):
            store.claim_least_busy(Platforms.TRN2, 512, lnc_config=2)
        assert _state_bytes(store) == before
        assert store.eligible_host_aliases(Platforms.TRN2, 512, lnc_config=2) == set()
        message = store.explain_unclaimable(Platforms.TRN2, 512, lnc_config=2)
        assert "1 with a host below its 128-core share" in message
        assert "too small (largest" not in message
        assert "reason unknown" not in message

    @pytest.mark.parametrize(
        ("needed", "lnc_config", "match"),
        [
            pytest.param(0, 1, "positive", id="zero_request"),
            pytest.param(-2, 1, "positive", id="negative_request"),
            pytest.param(4, 0, "lnc_config", id="zero_lnc"),
            pytest.param(257, 2, "divisible", id="physical_not_divisible_by_lnc"),
        ],
    )
    def test_invalid_request_raises_without_mutation(self, store, needed, lnc_config, match):
        # A single host beside the deployment: validation precedes placement for both.
        store._update(lambda s: HostState([*_deployment("L", prefix="m"), _record("h0", num_physical_cores=64)]))
        before = _state_bytes(store)
        for call in (store.claim_least_busy, store.eligible_host_aliases, store.explain_unclaimable):
            with pytest.raises(ValueError, match=match):
                call(Platforms.TRN2, needed, lnc_config=lnc_config)
        assert _state_bytes(store) == before

    def test_single_host_request_divisible_by_lnc_is_claimed(self, store):
        store._update(lambda s: HostState([_record("h0", num_physical_cores=64)]))
        assert store.claim_least_busy(Platforms.TRN2, 4, lnc_config=2).host_id == "h0"


class TestIncompatibleDeploymentFailFast:
    """A request only multi-node deployments can hold fails at the claim, naming why each deployment
    cannot serve it, once nothing in the pool could ever hold it; anything in the pool that might
    still serve it keeps the caller waiting."""

    FULL = 512
    LNC = 2

    @staticmethod
    def _unaddressed() -> list[HostRecord]:
        """A complete deployment that cannot run multi-node work: a3 has no collective address."""
        return [*_deployment("A", members=3, size=4), _member("a3", "A", 3)]

    def _claim(self, store):
        return store.claim_least_busy(Platforms.TRN2, self.FULL, lnc_config=self.LNC)

    def test_claim_fails_fast_naming_every_deployment(self, store):
        # Availability does not matter: neither deployment could run the request once its hosts were free.
        store._update(
            lambda s: HostState(
                [
                    *_unavailable(self._unaddressed(), "a0"),
                    *_deployment("B", members=2),
                    _record("small", num_physical_cores=128, available=False),
                ]
            )
        )
        before = _state_bytes(store)
        with pytest.raises(IncompatibleDeploymentsError) as exc:
            self._claim(store)
        assert set(exc.value.reasons) == {"A", "B"}
        assert "no collective address is recorded for a3" in exc.value.reasons["A"]
        assert "it has 2 hosts" in exc.value.reasons["B"]
        message = str(exc.value)
        assert "512 physical cores at lnc_config=2 on platform trn2" in message
        assert "deployment A" in message and "deployment B" in message
        assert _state_bytes(store) == before

    @pytest.mark.parametrize(
        "might_serve",
        [
            pytest.param(_deployment("B", members=3, size=4), id="incomplete_deployment"),
            pytest.param(_unavailable(_deployment("B"), "b2"), id="busy_suitable_deployment"),
            pytest.param(
                [_member(f"b{rank}", "B", rank, num_physical_cores=0 if rank == 0 else 128) for rank in range(4)],
                id="unprobed_deployment",
            ),
            pytest.param([_record("big", num_physical_cores=1024, available=False)], id="busy_large_single_host"),
            pytest.param([_record("unprobed", num_physical_cores=0)], id="unprobed_single_host"),
        ],
    )
    def test_a_unit_that_might_still_serve_keeps_the_claim_waiting(self, store, might_serve):
        store._update(lambda s: HostState([*self._unaddressed(), *might_serve]))
        assert self._claim(store) is None

    def test_an_under_capacity_platform_keeps_the_claim_waiting(self, store):
        # More of the platform's hosts are still expected, and they may form a suitable deployment.
        store._update(lambda s: HostState(self._unaddressed(), under_capacity={Platforms.TRN2}))
        assert self._claim(store) is None
        store._update(lambda s: replace(s, under_capacity=set()))
        with pytest.raises(IncompatibleDeploymentsError):
            self._claim(store)

    def test_another_platforms_deployments_do_not_fail_the_claim(self, store):
        store._update(
            lambda s: HostState(
                [*_deployment("T", members=2, host_type=Platforms.TRN3_A0), _record("h0", num_physical_cores=128)]
            )
        )
        assert self._claim(store) is None

    def test_requests_up_to_the_threshold_claim_members_individually(self, store):
        store._update(lambda s: HostState(self._unaddressed()))
        claimed = store.claim_least_busy(Platforms.TRN2, MULTINODE_CORE_THRESHOLD)
        assert isinstance(claimed, HostRecord) and claimed.host_id == "a0"
        store._update(lambda s: replace(s, hosts=[replace(rec, available=False) for rec in s.hosts]))
        assert store.claim_least_busy(Platforms.TRN2, MULTINODE_CORE_THRESHOLD) is None


class TestPoisoned:
    """The per-platform poisoned set written by the background re-resolver and read by waiting workers."""

    def test_absent_file_is_not_poisoned(self, store):
        assert store.is_poisoned(Platforms.TRN2) is False  # no file yet

    def test_set_and_read_poison(self, store):
        store.initialize(_resolved("h1"))
        assert store.is_poisoned(Platforms.TRN2) is False  # default
        store.set_poisoned(Platforms.TRN2, True)
        assert store.is_poisoned(Platforms.TRN2) is True
        store.set_poisoned(Platforms.TRN2, False)
        assert store.is_poisoned(Platforms.TRN2) is False

    def test_poison_is_per_platform(self, store):
        # Poisoning one platform must not poison another.
        store.set_poisoned(Platforms.TRN2, True)
        assert store.is_poisoned(Platforms.TRN2) is True
        assert store.is_poisoned(Platforms.TRN3_A0) is False

    def test_poison_round_trips_through_disk(self, store):
        store.initialize(_resolved("h1"))
        store.set_poisoned(Platforms.TRN2, True)
        # A fresh store over the same dir reads the persisted set.
        reopened = HostStateStore(os.path.dirname(store.state_path))
        assert reopened.is_poisoned(Platforms.TRN2) is True

    def test_poison_is_preserved_across_host_mutations(self, store):
        # Poison is fleet metadata: per-host mutations (apply_resolved/mark_unavailable)
        # must not silently clear it — only set_poisoned(..., False) does.
        store.initialize(_resolved("h1"))
        store.set_poisoned(Platforms.TRN2, True)
        store.mark_unavailable("h1")
        store.apply_resolved(_resolved("h1", "h2"))
        assert store.is_poisoned(Platforms.TRN2) is True

    def test_no_op_set_skips_write(self, store):
        store.initialize(_resolved("h1"))
        before = os.path.getmtime(store.state_path)
        store.set_poisoned(Platforms.TRN2, False)  # not poisoned -> no write
        assert os.path.getmtime(store.state_path) == before

    def test_claim_raises_when_poisoned_and_no_host(self, store):
        # A claim with nothing to give AND a poisoned platform fails fast (unretriable),
        # rather than returning None — the caller must not keep retrying a dead platform.
        store.initialize(_resolved("h1"))
        store.mark_unavailable("h1")
        store.set_poisoned(Platforms.TRN2, True)
        with pytest.raises(FleetEmptyError, match="perpetually empty"):
            store.claim_least_busy(Platforms.TRN2, 1)

    def test_claim_returns_host_even_when_poisoned_if_one_is_available(self, store):
        # Recovery race: hosts are back but the poison flag isn't cleared yet (the
        # re-resolver sets hosts available and clears poison as two writes). A claimable
        # host wins over raising, so the worker uses the recovered host.
        store.initialize(_resolved("h1"))
        store.set_poisoned(Platforms.TRN2, True)
        assert store.claim_least_busy(Platforms.TRN2, 1).host_id == "h1"

    def test_claim_unaffected_by_other_platforms_poison(self, store):
        # A TRN2 claim must not raise just because TRN3_A0 is poisoned.
        store.initialize(_resolved("h1"))
        store.mark_unavailable("h1")
        store.set_poisoned(Platforms.TRN3_A0, True)
        assert store.claim_least_busy(Platforms.TRN2, 1) is None  # waits, does not raise

    def test_claim_returns_none_when_empty_but_not_poisoned(self, store):
        # Not poisoned + nothing claimable -> None (the caller waits), never raises.
        store.initialize(_resolved("h1"))
        store.mark_unavailable("h1")
        assert store.claim_least_busy(Platforms.TRN2, 1) is None


class TestUnderCapacity:
    """The per-platform under-capacity set, applied by ``apply_resolved`` in the same locked
    write as membership (so a host is never made available with a stale gate). An
    under-capacity platform has its available hosts withheld from claims, so work isn't piled
    onto the few that came up while the fleet is still scaling."""

    def test_absent_file_is_not_under_capacity(self, store):
        assert store.is_under_capacity(Platforms.TRN2) is False  # no file yet

    def test_apply_resolved_sets_and_clears_the_verdict(self, store):
        store.apply_resolved(_resolved("h1"), under_capacity={Platforms.TRN2})
        assert store.is_under_capacity(Platforms.TRN2) is True
        # A later cycle with the platform healthy clears it (the verdict is the whole set each time).
        store.apply_resolved(_resolved("h1"), under_capacity=set())
        assert store.is_under_capacity(Platforms.TRN2) is False

    def test_round_trips_through_disk(self, store):
        store.apply_resolved(_resolved("h1"), under_capacity={Platforms.TRN2})
        reopened = HostStateStore(os.path.dirname(store.state_path))
        assert reopened.is_under_capacity(Platforms.TRN2) is True

    def test_membership_only_apply_preserves_the_verdict(self, store):
        # apply_resolved without an under_capacity arg reconciles membership only, leaving the
        # existing verdict untouched — the standalone-membership use must not clear the gate.
        store.apply_resolved(_resolved("h1"), under_capacity={Platforms.TRN2})
        store.apply_resolved(_resolved("h1"))  # membership-only
        assert store.is_under_capacity(Platforms.TRN2) is True

    def test_claim_withheld_even_with_an_available_host(self, store):
        # The whole point: a healthy, claimable host is still withheld while its platform is
        # under-capacity — so the lone host that came up isn't bombarded.
        store.apply_resolved(_resolved("h1"), under_capacity={Platforms.TRN2})
        assert store.claim_least_busy(Platforms.TRN2, 1) is None

    def test_eligible_aliases_empty_when_under_capacity(self, store):
        # The startup wait reads eligibility through this; under-capacity reads as "no eligible
        # host" so a non-recoverable run keeps waiting instead of releasing workers.
        store.apply_resolved(_resolved("h1"), under_capacity={Platforms.TRN2})
        assert store.eligible_host_aliases(Platforms.TRN2, 1) == set()

    def test_clearing_under_capacity_restores_claims(self, store):
        # Once enough hosts come up and the refresher clears the flag, the withheld hosts
        # become claimable again.
        store.apply_resolved(_resolved("h1"), under_capacity={Platforms.TRN2})
        assert store.claim_least_busy(Platforms.TRN2, 1) is None
        store.apply_resolved(_resolved("h1"), under_capacity=set())
        assert store.claim_least_busy(Platforms.TRN2, 1).host_id == "h1"

    def test_poison_still_raises_when_under_capacity_and_poisoned(self, store):
        # Under-capacity withholds (returns None), but a poisoned platform with nothing
        # claimable still fails fast — poison's unretriable verdict wins over a plain wait.
        store.apply_resolved(_resolved("h1"), under_capacity={Platforms.TRN2})
        store.set_poisoned(Platforms.TRN2, True)
        with pytest.raises(FleetEmptyError, match="perpetually empty"):
            store.claim_least_busy(Platforms.TRN2, 1)

    def test_under_capacity_preserved_across_host_mutations(self, store):
        # Under-capacity is fleet metadata: a per-host mutation (mark_unavailable) must not
        # silently clear it — only another apply_resolved verdict does.
        store.apply_resolved(_resolved("h1"), under_capacity={Platforms.TRN2})
        store.mark_unavailable("h1")
        assert store.is_under_capacity(Platforms.TRN2) is True


class TestProvisionableCeiling:
    """The per-platform capacity ceiling (largest single host the fleet could ever provision),
    written by ``apply_resolved`` and enforced by ``claim_least_busy``: a request that exceeds
    it fails fast with RequestTooLargeError instead of returning None (waiting) for a host that
    can never appear. A platform absent from the map is unbounded — the guard is off."""

    def test_absent_file_and_default_is_unbounded(self, store):
        assert store.provisionable_ceiling_for(Platforms.TRN2) is None  # no file yet
        store.initialize(_resolved("h1"))
        assert store.provisionable_ceiling_for(Platforms.TRN2) is None  # default: no ceiling set

    def test_apply_resolved_sets_and_round_trips_through_disk(self, store):
        store.apply_resolved(_resolved("h1"), provisionable_ceiling={Platforms.TRN2: 8})
        assert store.provisionable_ceiling_for(Platforms.TRN2) == 8
        reopened = HostStateStore(os.path.dirname(store.state_path))
        assert reopened.provisionable_ceiling_for(Platforms.TRN2) == 8

    def test_membership_only_apply_preserves_the_ceiling(self, store):
        # apply_resolved without a ceiling arg reconciles membership only, leaving the existing
        # ceiling untouched (symmetric with the under_capacity contract).
        store.apply_resolved(_resolved("h1"), provisionable_ceiling={Platforms.TRN2: 8})
        store.apply_resolved(_resolved("h1"))  # membership-only
        assert store.provisionable_ceiling_for(Platforms.TRN2) == 8

    def test_ceiling_is_rewritten_whole_each_verdict(self, store):
        # Passing a ceiling replaces the whole map (a reshape is reflected), like under_capacity.
        store.apply_resolved(_resolved("h1"), provisionable_ceiling={Platforms.TRN2: 8})
        store.apply_resolved(_resolved("h1"), provisionable_ceiling={Platforms.TRN2: 128})
        assert store.provisionable_ceiling_for(Platforms.TRN2) == 128

    def test_claim_over_ceiling_fails_fast(self, store):
        # A request larger than the ceiling can never be served -> RequestTooLargeError, even
        # though a host IS available (it's just too small). This is the fail-fast the bug needed.
        store.apply_resolved(_resolved("h1", num_physical_cores=8), provisionable_ceiling={Platforms.TRN2: 8})
        with pytest.raises(RequestTooLargeError, match="Request needs 32 physical cores"):
            store.claim_least_busy(Platforms.TRN2, 32)

    def test_claim_at_or_under_ceiling_is_unaffected(self, store):
        # A request that fits the ceiling behaves normally: exactly-at-ceiling claims the host.
        store.apply_resolved(_resolved("h1", num_physical_cores=8), provisionable_ceiling={Platforms.TRN2: 8})
        assert store.claim_least_busy(Platforms.TRN2, 8).host_id == "h1"

    def test_no_ceiling_means_no_fast_fail(self, store):
        # Unbounded platform (no ceiling recorded): a too-big request falls through to the normal
        # wait (returns None), never RequestTooLargeError — the guard fires only on positive
        # knowledge. This is the backward-compatible default for stores that never set a ceiling.
        store.initialize(_resolved("h1", num_physical_cores=8))
        assert store.claim_least_busy(Platforms.TRN2, 32) is None

    def test_over_ceiling_wins_over_poison(self, store):
        # An impossible-size request should report the SIZING cause, not a generic poison error,
        # even when the platform is also poisoned — the ceiling check precedes the poison check.
        store.apply_resolved(_resolved("h1", num_physical_cores=8), provisionable_ceiling={Platforms.TRN2: 8})
        store.mark_unavailable("h1")
        store.set_poisoned(Platforms.TRN2, True)
        with pytest.raises(RequestTooLargeError, match="largest host the fleet can provision"):
            store.claim_least_busy(Platforms.TRN2, 32)

    @staticmethod
    def _add_busy_deployment(store, num_physical_cores: int) -> None:
        # Added after apply_resolved (which would mark rows absent from `resolved` unavailable);
        # members fit the ceiling and one is unavailable, so nothing can serve the request now.
        members = _unavailable(_deployment("L", prefix="m", num_physical_cores=num_physical_cores), "m1")
        store._update(lambda s: replace(s, hosts=[*s.hosts, *members]))

    def test_ceiling_skipped_above_multinode_threshold(self, store):
        # Known limitation: the ceiling bounds a single host, so a request a multi-node deployment
        # on the platform may serve never fails fast on size.
        store.apply_resolved(_resolved("h1", num_physical_cores=128), provisionable_ceiling={Platforms.TRN2: 128})
        self._add_busy_deployment(store, num_physical_cores=128)
        assert store.claim_least_busy(Platforms.TRN2, 512, lnc_config=2) is None

    def test_ceiling_applies_when_only_another_platform_has_a_deployment(self, store):
        store.apply_resolved(_resolved("h1", num_physical_cores=128), provisionable_ceiling={Platforms.TRN2: 128})
        members = [
            _member("t0", "T3", 0, host_type=Platforms.TRN3_A0),
            _member("t1", "T3", 1, host_type=Platforms.TRN3_A0),
        ]
        store._update(lambda s: replace(s, hosts=[*s.hosts, *members]))
        with pytest.raises(RequestTooLargeError):
            store.claim_least_busy(Platforms.TRN2, MULTINODE_CORE_THRESHOLD + 1)

    def test_claim_over_ceiling_fails_fast_above_threshold_without_deployments(self, store):
        store.apply_resolved(_resolved("h1", num_physical_cores=128), provisionable_ceiling={Platforms.TRN2: 128})
        with pytest.raises(RequestTooLargeError):
            store.claim_least_busy(Platforms.TRN2, MULTINODE_CORE_THRESHOLD + 1)

    def test_claim_at_threshold_over_ceiling_still_fails_fast(self, store):
        store.apply_resolved(_resolved("h1", num_physical_cores=64), provisionable_ceiling={Platforms.TRN2: 64})
        self._add_busy_deployment(store, num_physical_cores=64)
        with pytest.raises(RequestTooLargeError):
            store.claim_least_busy(Platforms.TRN2, MULTINODE_CORE_THRESHOLD)

    def test_ceiling_preserved_across_host_mutations(self, store):
        # The ceiling is fleet metadata: a per-host mutation (mark_unavailable) must not clear it.
        store.apply_resolved(_resolved("h1"), provisionable_ceiling={Platforms.TRN2: 8})
        store.mark_unavailable("h1")
        assert store.provisionable_ceiling_for(Platforms.TRN2) == 8


class TestTemporaryRandomSeed:
    """Tests for the temporary_random_seed context manager."""

    def setup_method(self) -> None:
        """Set a deterministic seed before each test."""
        random.seed(42)

    def teardown_method(self) -> None:
        """Reseed from system entropy so tests don't leak deterministic state."""
        random.seed()

    def test_restores_original_state(self) -> None:
        """RNG state before and after the context manager should be identical."""
        state_before = random.getstate()
        with temporary_random_seed(999):
            random.random()
        assert random.getstate() == state_before

    def test_choice_deterministic_with_same_seed(self) -> None:
        """Same temporary seed produces the same random.choice result."""
        items = ["host_a", "host_b", "host_c"]

        with temporary_random_seed(123):
            first = random.choice(items)

        with temporary_random_seed(123):
            second = random.choice(items)

        assert first == second

    def test_outer_sequence_unchanged_with_choice(self) -> None:
        """random.choice inside the context manager should not alter the outer RNG sequence."""
        expected_next = random.choice(["a", "b", "c"])

        random.seed(42)
        with temporary_random_seed(999):
            random.choice(["a", "b", "c"])
        assert random.choice(["a", "b", "c"]) == expected_next


class TestOwnerVsParticipantSplit:
    """The authoritative whole-fleet mutations live only on OwnerHostStateStore, which only
    the controller (no PYTEST_XDIST_WORKER in env) may construct. Workers get the base store,
    which simply lacks those methods."""

    _OWNER_ONLY = ("reset", "apply_resolved", "set_poisoned")

    @pytest.mark.parametrize("method", _OWNER_ONLY)
    def test_base_store_lacks_owner_mutations(self, method):
        # A worker holding a base store can't perform a controller-only mutation: the method
        # isn't there at all (AttributeError in review), not a silent cross-process write.
        with tempfile.TemporaryDirectory() as d:
            assert not hasattr(HostStateStore(d), method)

    @pytest.mark.parametrize("method", _OWNER_ONLY)
    def test_owner_store_has_owner_mutations(self, method):
        with tempfile.TemporaryDirectory() as d:
            assert callable(getattr(OwnerHostStateStore(d), method))

    def test_owner_store_construction_in_worker_raises(self, monkeypatch):
        # In an xdist worker (PYTEST_XDIST_WORKER set), constructing the owner store is a hard
        # error — only the controller owns fleet-wide reset/reconcile/poison.
        monkeypatch.setenv(PYTEST_XDIST_WORKER_ENV, "gw3")
        with tempfile.TemporaryDirectory() as d:
            with pytest.raises(RuntimeError, match="controller-only"):
                OwnerHostStateStore(d)

    def test_owner_is_a_host_state_store(self):
        # Owner extends base, so anything typed for the participant store accepts an owner one
        # (e.g. the refresher passing its owner store where reads/claims also happen).
        with tempfile.TemporaryDirectory() as d:
            assert isinstance(OwnerHostStateStore(d), HostStateStore)

    def test_worker_can_still_construct_base_store(self, monkeypatch):
        # The guard is owner-only: a worker builds its participant store normally.
        monkeypatch.setenv(PYTEST_XDIST_WORKER_ENV, "gw3")
        with tempfile.TemporaryDirectory() as d:
            assert isinstance(HostStateStore(d), HostStateStore)


class TestRecordProbedHosts:
    """The participant-side probe write: capacity and deployment land on existing rows only,
    with every other piece of bookkeeping left untouched."""

    @staticmethod
    def _probed(
        alias: str,
        num_physical_cores: int = 128,
        logical_host_id: str | None = None,
        logical_host_rank: int | None = None,
        logical_host_size: int | None = None,
    ) -> ResolvedHost:
        return ResolvedHost(
            alias, Platforms.TRN2, num_physical_cores, logical_host_id, logical_host_rank, logical_host_size
        )

    def test_a_worker_store_can_record(self, monkeypatch):
        # Plain-target probing runs in every xdist worker, so the base store must expose it.
        monkeypatch.setenv(PYTEST_XDIST_WORKER_ENV, "gw3")
        with tempfile.TemporaryDirectory() as d:
            worker_store = HostStateStore(d)
            worker_store.initialize([ResolvedHost("a", Platforms.TRN2)])
            worker_store.record_probed_hosts([self._probed("a", num_physical_cores=64)])
            state = worker_store.read()
            assert state is not None
            assert state.hosts[0].resolved.num_physical_cores == 64

    def test_records_capacity_and_deployment_preserving_bookkeeping(self, store):
        store._update(
            lambda s: HostState(
                [
                    _record("a", work_queue_depth=4, available=False),
                    _record("b", work_queue_depth=2),
                    _record("other", work_queue_depth=7, num_physical_cores=32),
                ],
                poisoned={Platforms.TRN3},
                under_capacity={Platforms.TRN2},
                provisionable_ceiling={Platforms.TRN2: 128},
            )
        )
        store.record_probed_hosts([self._probed("a", 128, "dep-1", 1, 2), self._probed("b", 128, "dep-1", 0, 2)])
        state = store.read()
        by_alias = {rec.resolved.ssh_host: rec for rec in state.hosts}
        assert [rec.resolved.ssh_host for rec in state.hosts] == ["a", "b", "other"]
        assert by_alias["a"].resolved == _member("a", "dep-1", 1, size=2).resolved
        assert by_alias["b"].resolved == _member("b", "dep-1", 0, size=2).resolved
        # Availability and depth are the store's, never the probe's.
        assert (by_alias["a"].available, by_alias["a"].work_queue_depth) == (False, 4)
        assert (by_alias["b"].available, by_alias["b"].work_queue_depth) == (True, 2)
        # A row that was not probed is untouched (and not marked unavailable).
        assert by_alias["other"] == _record("other", work_queue_depth=7, num_physical_cores=32)
        assert state.poisoned == {Platforms.TRN3}
        assert state.under_capacity == {Platforms.TRN2}
        assert state.provisionable_ceiling == {Platforms.TRN2: 128}

    def test_zero_cores_and_missing_deployment_keep_known_values(self, store):
        known = _member("a", "dep-1", 3, size=4, num_physical_cores=128, work_queue_depth=5)
        store._update(lambda s: HostState([known]))
        store.record_probed_hosts([self._probed("a", num_physical_cores=0)])
        assert store.read().hosts == [known]

    def test_positive_cores_refresh_without_erasing_a_known_deployment(self, store):
        store._update(lambda s: HostState([_member("a", "dep-1", 3, size=4, num_physical_cores=64)]))
        store.record_probed_hosts([self._probed("a", num_physical_cores=128)])
        assert store.read().hosts[0].resolved == _member("a", "dep-1", 3, size=4, num_physical_cores=128).resolved

    def test_unknown_alias_is_not_added(self, store):
        store._update(lambda s: HostState([_record("a", num_physical_cores=64)]))
        store.record_probed_hosts([self._probed("ghost", logical_host_id="dep-1", logical_host_rank=0)])
        assert [rec.resolved.ssh_host for rec in store.read().hosts] == ["a"]

    def test_store_platform_wins_over_the_probe(self, store):
        store._update(lambda s: HostState([_record("a", Platforms.TRN3)]))
        store.record_probed_hosts([self._probed("a", num_physical_cores=64)])
        resolved = store.read().hosts[0].resolved
        assert (resolved.host_type, resolved.num_physical_cores) == (Platforms.TRN3, 64)

    def test_nothing_probed_skips_the_write(self, store):
        store.record_probed_hosts([])
        assert store.read() is None  # no file was created
