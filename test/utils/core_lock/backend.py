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
"""``LockBackend``: the lock operations on one host, whichever way the host serves them."""

from types import FunctionType
from typing import Any, Protocol

from ..scripts.remote_lock_scripts import LockResult


class RemoteCaller(Protocol):
    """What a backend needs of its executor: running a shipped function on the host, as ``RemoteExecutor`` does."""

    def call_function(self, func: FunctionType, *, timeout: float | None = None, **kwargs: Any) -> Any: ...


class LockBackend(Protocol):
    """The lock operations on one host.

    Each is the remote_lock_scripts function of the same name without ``locks_file`` and
    ``version``, which the backend supplies, except that ``release`` must name the entry the cores
    were committed under: trn-lockd refuses a release without one. A unit test keeps the two in step.
    """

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
    ) -> LockResult: ...

    def probe(self, total_cores: int, num_physical: int, timeout_seconds: int) -> LockResult: ...

    def dequeue(self, total_cores: int, entry_id: str, caller_id: str | None = None) -> LockResult: ...

    def release(
        self,
        core_ids: list[int],
        caller_id: str | None = None,
        expected_expiry: int | None = None,
        clean_exit: bool = True,
        *,
        entry_id: str,
    ) -> LockResult: ...

    def is_host_draining(self) -> LockResult: ...

    def drain(self, timeout_seconds: int) -> LockResult: ...

    def undrain(self) -> LockResult: ...
