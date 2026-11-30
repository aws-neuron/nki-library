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
"""Command-line client for trn-lockd, the host-local core-lock daemon.

Sends one request to the daemon socket and prints the JSON response on stdout.
For lock commands the exit code is the ``LockStatus`` exit code of the result, so
scripts can branch on it exactly as with the legacy helper CLI; transport and
request failures use the distinct ``ExitCode`` values below. ``request`` is the client
for other tools on the host too, such as the device-tool guards.

Run as a module so the sibling daemon module resolves::

    python3 -m <package>.trn_lock_cli ping
"""

import argparse
import json
import socket
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from .remote_lock_scripts import LockResult
from .trn_lockd import (
    DEFAULT_SOCKET_PATH,
    Command,
    ErrorCode,
    MalformedReplyError,
    Reply,
    ReplyError,
    Request,
    parse_reply,
    result_parser,
)


class ExitCode(IntEnum):
    """sysexits.h values; disjoint from LockStatus exit codes (0, 1, 10-15, 99)."""

    BAD_REQUEST = 64
    UNREACHABLE = 69
    INTERNAL = 70
    PROTOCOL = 76
    DENIED = 77


# The exit code for each error a daemon may answer.
_ERROR_EXIT_CODES = {
    ErrorCode.BAD_REQUEST: ExitCode.BAD_REQUEST,
    ErrorCode.DENIED: ExitCode.DENIED,
    ErrorCode.INTERNAL: ExitCode.INTERNAL,
}

DEFAULT_TIMEOUT_SECONDS = 30.0
# A request the daemon did not take is sent again after each of these delays; see request().
RETRY_DELAYS_SECONDS = (0.25, 1.0)


def request(
    socket_path: str,
    req: Request,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    retry_delays: Sequence[float] = RETRY_DELAYS_SECONDS,
) -> dict[str, Any]:
    """Send ``req`` and return the decoded reply line, all within ``timeout`` seconds, retries included.

    While time is left, the request is sent again after each of ``retry_delays`` when the daemon did
    not take it: it could not be reached (it is restarting, or its backlog is full), it closed the
    connection without a complete reply, or it answered ``internal``, as it does when it has too many
    connections. Never after a refused permission, ``bad_request`` or ``denied``. A request cut off
    without its reply may have been served; sending it again is then like retrying after a reply
    lost in transit, which the lock commands allow for.

    Raises ``OSError`` if the daemon cannot be reached or does not answer in time, and
    ``ValueError`` if the reply is not JSON or not a JSON object.
    """
    deadline = time.monotonic() + timeout
    payload = req.to_json().encode() + b"\n"
    for delay in retry_delays:
        try:
            reply = _exchange(socket_path, payload, deadline)
        except PermissionError:
            raise
        except OSError:
            if time.monotonic() + delay >= deadline:
                raise
        else:
            if not _is_internal_error(reply) or time.monotonic() + delay >= deadline:
                return reply
        time.sleep(delay)
    return _exchange(socket_path, payload, deadline)


def _exchange(socket_path: str, payload: bytes, deadline: float) -> dict[str, Any]:
    """One attempt: send ``payload`` and return the decoded reply line.

    Raises ``ConnectionError`` when the connection ends without a complete reply, another
    ``OSError`` when the daemon cannot be reached in time, and ``ValueError`` for a reply that
    cannot be used.
    """
    data = b""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(_remaining(deadline))
        sock.connect(socket_path)
        sock.settimeout(_remaining(deadline))
        sock.sendall(payload)
        while b"\n" not in data:
            sock.settimeout(_remaining(deadline))
            chunk = sock.recv(65536)
            if not chunk:
                break
            data += chunk
    line = data[: data.index(b"\n") + 1] if b"\n" in data else data
    if not line.endswith(b"\n"):
        ended = "before the end of its reply" if line else "without a reply"
        raise ConnectionError(f"lock daemon at {socket_path} closed the connection {ended}")
    try:
        reply = json.loads(line)
    except RecursionError as e:
        raise ValueError("reply is nested too deeply") from e
    if not isinstance(reply, dict):
        raise ValueError(f"reply is not a JSON object: {reply!r}")
    return reply


def _is_internal_error(reply: dict[str, Any]) -> bool:
    error = reply.get("error")
    return isinstance(error, dict) and error.get("code") == ErrorCode.INTERNAL.value


def _remaining(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("timed out")
    return left


# An entry id is what lets its holder release the entry's cores, and other users on the host can
# read a command line (/proc/<pid>/cmdline). The harness never puts one on a command line.
_ENTRY_ID_HELP = "Other users on the host can read a command line, so use an entry id here only for testing."


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trn_lock_cli", description="Talk to trn-lockd, the host-local core-lock daemon"
    )
    parser.add_argument("--socket", default=DEFAULT_SOCKET_PATH, help=f"daemon socket (default {DEFAULT_SOCKET_PATH})")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="seconds")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ping", help="Check the daemon is up; report its protocol and lock versions")

    p = sub.add_parser("poll", help="Enqueue/refresh/commit in the FIFO queue")
    p.add_argument("total_cores", type=int)
    p.add_argument("num_physical", type=int)
    p.add_argument("timeout_seconds", type=int)
    p.add_argument("entry_id", help=_ENTRY_ID_HELP)
    p.add_argument("--ready", action="store_true")
    p.add_argument("--lnc-config", dest="lnc_config", type=int, default=2)
    p.add_argument("--caller-id", dest="caller_id")
    p.add_argument("--hold", action="store_true")
    p.add_argument("--hold-cap-seconds", dest="hold_cap_seconds", type=int)

    p = sub.add_parser("probe", help="Read-only worst-case ETA peek")
    p.add_argument("total_cores", type=int)
    p.add_argument("num_physical", type=int)
    p.add_argument("timeout_seconds", type=int)

    p = sub.add_parser("dequeue", help="Leave the FIFO queue")
    p.add_argument("total_cores", type=int)
    p.add_argument("entry_id", help=_ENTRY_ID_HELP)
    p.add_argument("--caller-id", dest="caller_id")

    p = sub.add_parser("release", help="Release cores granted to an entry")
    p.add_argument("core_ids", type=int, nargs="+")
    p.add_argument(
        "--entry-id", dest="entry_id", required=True, help="the entry the cores were granted to. " + _ENTRY_ID_HELP
    )
    p.add_argument("--caller-id", dest="caller_id")
    p.add_argument("--expected-expiry", dest="expected_expiry", type=int)
    p.add_argument(
        "--no-clean-exit",
        dest="clean_exit",
        action="store_const",
        const=False,
        help="the run on these cores failed: drop their staged LNC history",
    )

    p = sub.add_parser("drain", help="Block new grants (administrators only)")
    p.add_argument("timeout_seconds", type=int)

    sub.add_parser("undrain", help="Allow new grants (administrators only)")
    sub.add_parser("check-draining", help="Report whether the host is draining")

    p = sub.add_parser("check-cores", help="Report which physical cores are not locked, or expire soon")
    p.add_argument("core_ids", type=int, nargs="+")
    p.add_argument("--min-remaining-seconds", dest="min_remaining_seconds", type=int)
    return parser


@dataclass(frozen=True)
class _ParsedCommand:
    """A parsed command line: its connection options and the daemon request it maps to."""

    options: argparse.Namespace
    request: Request


# Subcommands whose daemon command is not the subcommand with "-" replaced by "_".
_COMMAND_NAMES = {"check-draining": Command.IS_HOST_DRAINING}


def _split(argv: list[str]) -> _ParsedCommand:
    ns = _parser().parse_args(argv)
    skip = {"command", "socket", "timeout"}
    # Omitted optional values are left to the daemon's defaults.
    args = {k: v for k, v in vars(ns).items() if k not in skip and v is not None}
    if ns.command in _COMMAND_NAMES:
        command = _COMMAND_NAMES[ns.command]
    else:
        command = Command(ns.command.replace("-", "_"))
    return _ParsedCommand(ns, Request(command, args))


def _exit_code(reply: Reply) -> int:
    if isinstance(reply, ReplyError):
        return _ERROR_EXIT_CODES[reply.code]
    if isinstance(reply, LockResult):
        # A lock command exits with its LockStatus's exit code, as the legacy helper CLI does.
        return reply.status.exit_code
    return 0


def main(argv: list[str]) -> int:
    parsed = _split(argv)
    options, req = parsed.options, parsed.request
    try:
        raw = request(options.socket, req, timeout=options.timeout)
    except OSError as e:
        print(f"cannot reach lock daemon at {options.socket}: {e}", file=sys.stderr)
        return ExitCode.UNREACHABLE
    except ValueError as e:
        print(f"unusable reply from lock daemon at {options.socket}: {e}", file=sys.stderr)
        return ExitCode.PROTOCOL
    print(json.dumps(raw))
    try:
        reply = parse_reply(raw, result_parser(req.command))
    except MalformedReplyError as e:
        print(f"unusable reply from lock daemon at {options.socket}: {e}", file=sys.stderr)
        return ExitCode.PROTOCOL
    return _exit_code(reply)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
