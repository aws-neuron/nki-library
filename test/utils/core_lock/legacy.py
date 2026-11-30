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
"""``LegacyLockBackend``: the lock operations through the client-deployed lock helper."""

from ..scripts.remote_lock_scripts import LockResult
from . import client as lock_client


class LegacyLockBackend:
    """``LockBackend`` through the client-deployed lock helper, run under flock on the host.

    Each lock operation makes exactly the remote call of the module-level function of the same
    name, with the host's locking protocol version. ``release_by_expiry`` is the helper's release
    that names no entry, which only this backend serves.
    """

    def __init__(self, executor, host_locking_version: int) -> None:
        # A RemoteExecutor or a fabric2 Connection, as the module functions take.
        self._executor = executor
        self._version = host_locking_version

    def poll(
        self,
        total_cores: int,
        num_physical: int,
        timeout_seconds: int,
        entry_id: str,
        ready: bool,
        lnc_config: int,
        caller_id: str | None = None,
        hold: bool = False,
        hold_cap_seconds: int | None = None,
    ) -> LockResult:
        return lock_client.poll(
            self._executor,
            total_cores,
            num_physical,
            timeout_seconds,
            self._version,
            entry_id,
            ready,
            lnc_config,
            caller_id=caller_id,
            hold=hold,
            hold_cap_seconds=hold_cap_seconds,
        )

    def probe(self, total_cores: int, num_physical: int, timeout_seconds: int) -> LockResult:
        return lock_client.probe(self._executor, total_cores, num_physical, timeout_seconds, self._version)

    def dequeue(self, total_cores: int, entry_id: str, caller_id: str | None = None) -> LockResult:
        return lock_client.dequeue(self._executor, total_cores, self._version, entry_id, caller_id=caller_id)

    def release(
        self,
        core_ids: list[int],
        caller_id: str | None = None,
        expected_expiry: int | None = None,
        clean_exit: bool = True,
        *,
        entry_id: str,
    ) -> LockResult:
        return lock_client.release(
            self._executor,
            core_ids,
            self._version,
            caller_id=caller_id,
            expected_expiry=expected_expiry,
            clean_exit=clean_exit,
            entry_id=entry_id,
        )

    def release_by_expiry(
        self, core_ids: list[int], expected_expiry: int, caller_id: str | None = None, clean_exit: bool = True
    ) -> LockResult:
        """Release the ``core_ids`` still locked until ``expected_expiry``, under whichever entry.

        For a helper that predates the entry id, and for locks that one wrote without an owner (see
        ``CoreLockManager.release``). trn-lockd has neither, and requires the entry.
        """
        return lock_client.release(
            self._executor,
            core_ids,
            self._version,
            caller_id=caller_id,
            expected_expiry=expected_expiry,
            clean_exit=clean_exit,
        )

    def is_host_draining(self) -> LockResult:
        return lock_client.is_host_draining(self._executor, self._version)

    def drain(self, timeout_seconds: int) -> LockResult:
        return lock_client.drain(self._executor, timeout_seconds, self._version)

    def undrain(self) -> LockResult:
        return lock_client.undrain(self._executor, self._version)
