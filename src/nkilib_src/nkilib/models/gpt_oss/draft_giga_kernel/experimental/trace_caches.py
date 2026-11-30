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

"""One reset for all trace-scoped module state in this vendored kernel.

The package keeps two kinds of state in module globals that are valid only within a single
trace:

* **Block-table memos**, keyed on ``id()`` of trace-local tensors -- values CPython recycles.
* **The DMA-name scope**, which qualifies every ``dma_name()`` and carries the
  duplicate-detection table.

Left populated, the next kernel traced in the same process misuses the previous trace's
state: a memo can hand back another trace's tensor, and a leaked scope makes an unrelated
kernel emit names and trip ``dma_name()``'s duplicate handling. Both only show up with two
kernels traced in one process.

**Every outermost ``@nki.jit`` entry point in this package must call this first.** Resetting
on entry rather than on exit is deliberate: a trace that raises part-way through never
reaches its own cleanup, and an entry point that never sets state can still inherit it.

``attention_block_tkg`` deliberately does not reset: it is ``@nki.jit`` but is also called as
a sub-kernel by the decode layer, so clearing there would wipe the enclosing kernel's memos
mid-trace.

The imports are function-local on purpose: this module is imported by the entry points, and
one cache lives in ``transformer/attention_block_tkg.py``, which is itself an entry point.
Deferring the imports to call time breaks that cycle.
"""


def reset_trace_state() -> None:
    """Clear all trace-scoped module state. Call on entry to each outermost ``@nki.jit`` kernel."""
    from ..core.attention.attention_tkg import _ABT_CACHE, _ABT_V_REARRANGED_CACHE
    from ..core.utils.dma_names import set_dma_name_scope
    from .transformer.attention_block_tkg import _ABT_FOLD_CACHE, _CONST_IOTA_CACHE

    # Memos keyed on id() of trace-local tensors.
    _ABT_CACHE.clear()
    _ABT_V_REARRANGED_CACHE.clear()
    _ABT_FOLD_CACHE.clear()
    # Cached iota tiles are SBUF tensors belonging to THIS trace.
    _CONST_IOTA_CACHE.clear()
    # Turn DMA naming off and drop the duplicate-detection table. A kernel that wants names re-scopes
    # immediately after this call; one that does not stays inert even though the call sites naming
    # uses live in shared sub-kernels.
    set_dma_name_scope(None)
