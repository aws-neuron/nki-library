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

"""Unique tensor names for bodies traced more than once in one kernel.

The tracer rejects a repeated ``nl.ndarray(name=...)`` within one trace. The gigakernel traces each
layer body once per layer, so every tensor a layer body names goes through :func:`unique_name`,
which appends a counter that never repeats within a thread. The counter is per thread because the
simulator traces the two LNC2 programs in parallel threads; each must issue the same names.

:func:`reset_trace_names` restarts that counter at the top of the entry point, so two traces of the
same kernel produce the same names. It covers only names issued here: tensors named through the
vendored allocator (``core/utils/allocator.py``, used by the dense MLP) are uniqued by that
module's own registry, which is not reset.
"""

import threading

_STATE = threading.local()


def unique_name(base: str) -> str:
    """Return ``base`` with a counter suffix that never repeats.

    Args:
        base (str): Human-readable stem, e.g. ``"hidden_normed_shard"``.

    Returns:
        str: ``f"{base}_{n}"`` with ``n`` never repeating.
    """
    count = getattr(_STATE, "count", 0) + 1
    _STATE.count = count
    return f"{base}_{count}"


def reset_trace_names() -> None:
    """Restart the :func:`unique_name` counter, so two traces of one kernel emit identical names.

    Uniqueness does not depend on it. The entry point calls it before tracing any layer.
    """
    _STATE.count = 0


__all__ = ["reset_trace_names", "unique_name"]
