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

"""
Manual-address SBUF stack and heap allocator for the vendored decode MLP.

The stack grows up from the lower bound and is freed per scope; the heap grows down from the upper
bound and is freed explicitly with :meth:`SbufManager.pop_heap`.
"""

import nki.language as nl

from .kernel_assert import kernel_assert

# Issued tensor names, so no two allocations can hand the tracer the same one. See
# ``SbufManager._get_prefixed_name`` for why this is needed and why it is module level.
_TENSOR_NAME_COUNTS: dict[str, int] = {}


def unique_tensor_name(name: str) -> str:
    """Return ``name`` the first time it is seen, then ``name__1``, ``name__2``, ...

    Every name handed to the tracer must be unique within one trace (see
    ``SbufManager._get_prefixed_name``). ``SbufManager`` routes its own allocations through
    here; sub-kernels that call :func:`nl.ndarray` directly -- PSUM tiles, whose address the
    caller computes itself -- must call this explicitly, because a sub-kernel cannot see how
    many times its caller will emit it.

    The registry is never reset, so a name's suffix counts every earlier issue in the process,
    including earlier traces. ``trace_names.reset_trace_names`` does not touch it.
    """
    seen = _TENSOR_NAME_COUNTS.get(name)
    if seen is None:
        _TENSOR_NAME_COUNTS[name] = 0
        return name
    seen += 1
    _TENSOR_NAME_COUNTS[name] = seen
    return f"{name}__{seen}"


def sizeinbytes(dtype):
    """Bytes per element of the two dtypes the decode MLP allocates: fp32 and bf16."""
    if str(dtype) == str(nl.float32):
        return 4
    if str(dtype) == str(nl.bfloat16):
        return 2
    kernel_assert(False, f"dtype size unknown! {dtype}")


def align_to(value, alignment):
    # This function is copied from the llvm::alignTo
    return ((value + alignment - 1) // alignment) * alignment


def num_elts(shape):
    res = 1
    for i in range(len(shape)):
        res = res * shape[i]
    return res


class SbufManager(nl.NKIObject):
    def __init__(self, sb_lower_bound: int, sb_upper_bound: int):
        """
        Manage the contiguous SBUF region ``[sb_lower_bound, sb_upper_bound)`` with manual addresses.

        :param sb_lower_bound: lower bound of the region; the stack grows up from it.
        :param sb_upper_bound: upper bound of the region; the heap grows down from it.
        """
        self.stack_curr_addr = sb_lower_bound
        self.heap_curr_addr = sb_upper_bound
        self.scope_starts: list[int] = []
        self.heap_addrs = []  # saved heap_curr_addr before each alloc, for exact pop restore
        self.prefix = ''

    def _get_prefixed_name(self, name):
        """Apply prefix to tensor name, keeping every issued name unique.

        The tracer rejects a repeated tensor name outright (``duplicate op name '<name>'``), and a
        prefix is only as unique as the caller's scope naming, so the collision is disambiguated here
        rather than pushed onto every call site. The registry is module level because the tracer's
        name set is per MLIR context, which one kernel can share across several allocator instances.
        """
        if name is None:
            return None
        return unique_tensor_name(f"{self.prefix}{name}")

    def open_scope(self):
        """Open a stack scope. SBUF allocated on the stack is freed when its scope closes."""
        self.scope_starts.append(self.stack_curr_addr)

    def close_scope(self):
        """Close the current stack scope, freeing every tensor allocated within it."""
        self.stack_curr_addr = self.scope_starts.pop()

    def alloc_stack(self, shape, dtype, buffer=nl.sbuf, name=None, align=None):
        """
        Allocate a tensor on the stack, freed when the current scope closes.

        :param shape: shape of the tensor to be allocated
        :param dtype: dtype of the tensor to be allocated
        :param buffer: type of the buffer, only nl.sbuf is supported
        :param name: name of the tensor
        :param align: Alignment requirement of the address; defaults to the element size.
        :return: a sbuf tensor described above.
        """
        kernel_assert(buffer == nl.sbuf, "alloc_stack is only supported for SBUF tensors")
        bytes_per_partition = num_elts(shape[1:]) * sizeinbytes(dtype)
        kernel_assert(self.stack_curr_addr + bytes_per_partition <= self.heap_curr_addr, "Stack out of memory")
        kernel_assert(self.scope_starts, "Cannot allocate in stack without an open scope")

        if align == None:
            align = sizeinbytes(dtype)
        self.stack_curr_addr = align_to(self.stack_curr_addr, align)
        mloc = nl.ndarray(
            shape=shape,
            dtype=dtype,
            buffer=buffer,
            name=self._get_prefixed_name(name),
            address=(0, self.stack_curr_addr),
        )
        self.stack_curr_addr = self.stack_curr_addr + bytes_per_partition
        return mloc

    def alloc_heap(self, shape, dtype, buffer=nl.sbuf, name=None, align=None):
        """
        Allocate a tensor on the heap. It is not freed when a scope closes; release it with pop_heap().

        :param shape: shape of the tensor to be allocated
        :param dtype: dtype of the tensor to be allocated
        :param buffer: type of the buffer, only nl.sbuf is supported
        :param name: name of the tensor
        :param align: Alignment requirement of the address; defaults to 4.
        :return: a sbuf tensor described above.
        """
        kernel_assert(buffer == nl.sbuf, "alloc_heap is only supported for SBUF tensors")
        bytes_per_partition = num_elts(shape[1:]) * sizeinbytes(dtype)
        kernel_assert(self.stack_curr_addr + bytes_per_partition <= self.heap_curr_addr, "Heap out of memory")

        # Save pre-alloc address for exact restore in pop_heap
        pre_alloc_addr = self.heap_curr_addr

        if align == None:
            align = 4

        self.heap_curr_addr -= bytes_per_partition
        self.heap_curr_addr = align_to(self.heap_curr_addr - (align - 1), align)  # heap grows down, so should the align
        mloc = nl.ndarray(
            shape=shape,
            dtype=dtype,
            buffer=buffer,
            name=self._get_prefixed_name(name),
            address=(0, self.heap_curr_addr),
        )
        self.heap_addrs.append(pre_alloc_addr)
        return mloc

    def pop_heap(self):
        """Free the most recent heap allocation."""
        kernel_assert(self.heap_addrs, "Heap underflow: pop called on empty heap")
        # Restore heap_curr_addr to the exact value before this alloc
        self.heap_curr_addr = self.heap_addrs.pop()

    def get_free_space(self):
        return self.heap_curr_addr - self.stack_curr_addr

    def get_stack_curr_addr(self):
        return self.stack_curr_addr

    def set_name_prefix(self, prefix):
        self.prefix = prefix

    def get_name_prefix(self):
        return self.prefix
