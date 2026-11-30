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
"""Core locking on the remote hosts.

``client`` runs the lock operations on a host over SSH, the lock backends (``LockBackend``) serve them through the
legacy lock helper or trn-lockd, and ``manager`` orchestrates them for one host: acquiring, holding and releasing its
cores, with metrics, version checks and contention tracking.
"""

from .backend import LockBackend, RemoteCaller
from .daemon import (
    DaemonLockBackend,
    LockDaemonError,
    LockDaemonInternalError,
    LockDaemonProtocolError,
    LockDaemonRejectedError,
    LockDaemonUnavailableError,
    connect_daemon_backend,
)
from .legacy import LegacyLockBackend

__all__ = [
    "DaemonLockBackend",
    "LegacyLockBackend",
    "LockBackend",
    "LockDaemonError",
    "LockDaemonInternalError",
    "LockDaemonProtocolError",
    "LockDaemonRejectedError",
    "LockDaemonUnavailableError",
    "RemoteCaller",
    "connect_daemon_backend",
]
