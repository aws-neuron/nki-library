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
"""Unit tests for the write-only HBM placement gate used by the chunked MoE hardware tests."""

import io
import json
import tarfile

import pytest

from test.integration.nkilib.experimental.collectives.a2av_train.neff_overlap_gate import (
    NEFF_HEADER_BYTES,
    UNNAMED,
    HbmBuffer,
    assert_no_write_only_buffers,
    buffer_name,
    buffers_from_def,
    kernel_scope_hbm_allocations,
    locate_write_only,
    name_kernel_scope_buffers,
    write_only_hbm_buffers,
)

_HBM = "#nisa.mem<shared_hbm>>"


def _alloc(ssa, shape, name=None, indent=6):
    loc = f'loc("{name}"(callsite("k.py":1:1)))' if name else 'loc(callsite("k.py":1:1))'
    return " " * indent + f"{ssa} = nisa.alloc auto_release : memref<{shape}xbf16, {_HBM} {loc}"


def _copy(dst, src, dst_mem="shared_hbm", src_mem="shared_hbm"):
    return (
        f"      %t = nisa.dma_copy(dst<128| 1>=view(memref<64x1xbf16, #nisa.mem<{dst_mem}>> {dst}, bf16, [64])[d0], "
        f"src<128| 1>=memref<128x1xbf16, #nisa.mem<{src_mem}>> {src}[d0, d1]) engine=dma"
    )


def _module(*functions):
    return (
        "module {\n"
        + "".join(f"  func.func @k_lnc{i}() {{\n" + "\n".join(body) + "\n  }\n" for i, body in enumerate(functions))
        + "}\n"
    )


def _var(offset, size, space="static-tmp", rows=None):
    var = {"type": "virtual", "backing_variable": space, "backing_variable_off": offset, "size": size}
    if rows is not None:
        var["shape"] = [rows, 1]
    return var


def _write_case(path, module, subgraphs):
    (path / "artifacts").mkdir(parents=True)
    (path / "artifacts" / "module.mlir").write_text(module)
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as tar:
        for sg, variables in subgraphs.items():
            data = json.dumps({"var": variables}).encode()
            info = tarfile.TarInfo(f"{sg}/def.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    (path / "file.neff").write_bytes(b"\0" * NEFF_HEADER_BYTES + payload.getvalue())


def test_buffer_name_drops_instance_prefix_and_subgraph_suffix():
    assert buffer_name("inst__I-33-0:s_chunked_dx_sg0000") == "s_chunked_dx"
    assert buffer_name("inst__I-33-0:s_chunked_dx_sg0000{0}") == "s_chunked_dx"
    assert buffer_name("nki_shared_scratch_7_sg0000") == "nki_shared_scratch_7"


def test_buffers_skip_variables_without_backing_offset():
    buffers = buffers_from_def({"var": {"a": _var(0, 64), "out": {"type": "output", "size": 64}}})
    assert [b.name for b in buffers] == ["a"]


def test_written_and_never_read_buffers_are_found():
    module = _module(
        [
            _alloc("%mem_1", "64x1", "used"),
            _alloc("%mem_2", "64x1", "write_only"),
            _alloc("%mem_3", "64x1", "result"),
            _copy("%mem_1", "%sb", src_mem="sbuf"),
            _copy("%mem_2", "%sb", src_mem="sbuf"),
            _copy("%mem_3", "%mem_1"),
            "      %b = nisa.core_barrier(memref<64x1xbf16, #nisa.mem<shared_hbm>> %mem_2, cores = [0, 1])",
            "    return %mem_3 : memref<64x1xbf16, #nisa.mem<shared_hbm>>",
        ]
    )
    assert write_only_hbm_buffers(module) == ["write_only"]


def test_collective_operands_are_writes_and_reads():
    """Collectives write through ``dsts``/``dst`` and read ``srcs``/``src``/``metadata``, as in the kernels."""
    hbm = "#nisa.mem<shared_hbm>>"
    module = _module(
        [
            _alloc("%mem_1", "2x1", "gate_src"),
            _alloc("%mem_2", "2x1", "gate_dst"),
            _alloc("%mem_3", "8x512", "send"),
            _alloc("%mem_4", "8x512", "recv"),
            _alloc("%mem_5", "4x8", "meta"),
            _copy("%mem_1", "%sb", src_mem="sbuf"),
            _copy("%mem_3", "%sb", src_mem="sbuf"),
            _copy("%mem_5", "%sb", src_mem="sbuf"),
            f"      %g = nisa.all_reduce(dsts<2| 1>=view(memref<2x1xf32, {hbm} %mem_2, f32, [2])[d0 + d1], "
            f"srcs<2| 1>=view(memref<2x1xf32, {hbm} %mem_1, f32, [2])[d0 + d1], reduce_op=add) engine=gpsimd",
            f"      %t = nisa.all_to_all_v(dst<8| 512>=view(memref<8x512xbf16, {hbm} %mem_4, bf16, [4096])[d0], "
            f"src<8| 512>=view(memref<8x512xbf16, {hbm} %mem_3, bf16, [4096])[d0], "
            f"metadata<4| 8>=view(memref<4x8xui32, {hbm} %mem_5, ui32, [32])[d0]) engine=gpsimd",
            _copy("%sb", "%mem_4", dst_mem="sbuf"),
        ]
    )
    assert write_only_hbm_buffers(module) == ["gate_dst"]


def test_reads_on_another_core_and_ssa_redefinition_are_handled():
    core0 = [_alloc("%mem_1", "64x1", "shared"), _copy("%mem_1", "%sb", src_mem="sbuf")]
    core1 = [
        _alloc("%mem_1", "64x1", "shared"),
        _copy("%sb", "%mem_1", dst_mem="sbuf"),
        _alloc("%mem_9", "64x1", "first"),
        _alloc("%mem_9", "64x1", "second"),
        _copy("%mem_9", "%sb", src_mem="sbuf"),
        _alloc("%mem_5", "64x1"),
        _copy("%mem_5", "%sb", src_mem="sbuf"),
    ]
    assert write_only_hbm_buffers(_module(core0, core1)) == [UNNAMED, "second"]


def test_kernel_scope_allocations_skip_loop_bodies_and_results():
    module = _module(
        [
            _alloc("%mem_1", "64x1", "indices", indent=4),
            _alloc("%mem_2", "128x1", indent=4),
            _alloc("%mem_3", "32x1", "result", indent=4),
            _alloc("%mem_4", "16x1", "in_loop"),
            "    return %mem_3 : memref<32x1xbf16, #nisa.mem<shared_hbm>>",
        ]
    )
    assert kernel_scope_hbm_allocations(module) == [("indices", 64, 128), (UNNAMED, 128, 256)]


def test_scratch_variables_are_named_only_when_every_size_matches():
    buffers = buffers_from_def(
        {
            "var": {
                "nki_shared_scratch_1_sg0000": _var(512, 256, rows=128),
                "nki_shared_scratch_0_sg0000": _var(0, 128, rows=64),
                "loop_sg0000": _var(1024, 64),
            }
        }
    )
    named = name_kernel_scope_buffers(buffers, [("indices", 64, 128), ("aff", 128, 256)])
    assert sorted(b.name for b in named) == ["aff", "indices", "loop"]
    assert name_kernel_scope_buffers(buffers, [("indices", 64, 128), ("aff", 128, 512)]) == buffers
    assert name_kernel_scope_buffers(buffers, [("indices", 64, 128)]) == buffers


def test_write_only_buffers_are_located_with_their_overlaps():
    buffers = [HbmBuffer("dx", "t", 4096, 8192), HbmBuffer("aff", "t", 4096, 2048), HbmBuffer("far", "t", 0, 64)]
    assert locate_write_only(["aff", "far", "gone"], buffers) == [
        "aff: written and never read; at [4096, +2048), overlaps dx [4096, +8192)",
        "far: written and never read; at [0, +64), overlaps nothing",
        "gone: written and never read; not located in def.json",
    ]


def test_gate_fails_on_any_write_only_buffer_and_passes_without_one(tmp_path):
    write_only = _module([_alloc("%mem_2", "64x1", "aff"), _copy("%mem_2", "%sb", src_mem="sbuf")])
    apart = tmp_path / "apart"
    _write_case(apart, write_only, {"sg00": {"dx_sg0000": _var(0, 8192), "aff_sg0000": _var(8192, 2048)}})
    with pytest.raises(AssertionError, match=r"aff: written and never read; at \[8192, \+2048\), overlaps nothing"):
        assert_no_write_only_buffers(str(apart))
    read_back = _module(
        [
            _alloc("%mem_2", "64x1", "aff"),
            _copy("%mem_2", "%sb", src_mem="sbuf"),
            _copy("%sb", "%mem_2", dst_mem="sbuf"),
        ]
    )
    clean = tmp_path / "clean"
    _write_case(clean, read_back, {"sg00": {"dx_sg0000": _var(0, 8192), "aff_sg0000": _var(0, 2048)}})
    assert_no_write_only_buffers(str(clean))


def test_kernel_scope_write_only_buffer_is_located_through_its_scratch_name(tmp_path):
    module = _module(
        [
            _alloc("%mem_1", "1024x1", "c_chunked_aff_grad", indent=4),
            _copy("%mem_1", "%sb", src_mem="sbuf"),
        ]
    )
    case = tmp_path / "case"
    _write_case(
        case, module, {"sg00": {"nki_shared_scratch_0_sg0000": _var(0, 2048, rows=1024), "dx_sg0000": _var(0, 4096)}}
    )
    with pytest.raises(
        AssertionError, match=r"c_chunked_aff_grad: written and never read; at \[0, \+2048\), overlaps dx"
    ):
        assert_no_write_only_buffers(str(case))
