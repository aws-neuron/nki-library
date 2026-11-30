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

"""ms_deformable_attention_sbuf_gather's SBUF plan and host-side support check, without running a kernel."""

import pytest
from nkilib_src.nkilib.experimental.deformable_attention import ms_deformable_attention_sbuf_gather as sg

_BEV_BASE = ((116, 200), (58, 100), (29, 50), (15, 25))
_DDETR = ((100, 134), (50, 67), (25, 34), (13, 17))
_SMALL = ((50, 45), (25, 21), (13, 9), (5, 7))

# (spatial shapes, N_p): every model call the kernel serves
_MODEL_CALLS = [
    (((15, 25),), 8),
    (((50, 50),), 4),
    (((23, 40),), 8),
    (((150, 150),), 4),
    (_BEV_BASE, 8),
    (((200, 200),), 4),
    (_DDETR, 4),
]


def _supported(
    n_heads=8,
    c_head=32,
    n_points=4,
    spatial_shapes=_SMALL,
    value_dtype="bfloat16",
    loc_dtype="float16",
    aw_dtype="float16",
    value_layout="BLNC",
    sampling_locations_layout="BQHLP2",
    align_corners=False,
    padding_mode="zeros",
    sbuf_bytes=sg._TRN3_SBUF_BYTES,
):
    return sg.sbuf_gather_supported(
        n_heads,
        c_head,
        n_points,
        spatial_shapes,
        value_dtype,
        loc_dtype,
        aw_dtype,
        value_layout,
        sampling_locations_layout,
        align_corners,
        padding_mode,
        sbuf_bytes,
    )


def test_trn3_budget_is_nki_s():
    # nki's table behind nl.tile_size.total_available_sbuf_size, which only answers inside a kernel
    import importlib

    table = importlib.import_module("nki.language._tile_size").__dict__["_SBUF_FMAX_BYTES"]
    assert sg._TRN3_SBUF_BYTES == table["gen4"]


@pytest.mark.parametrize("shapes, n_points", _MODEL_CALLS)
@pytest.mark.parametrize("coord_dtype", ["float16", "bfloat16", "float32"])
def test_model_calls_fit(shapes, n_points, coord_dtype):
    assert _supported(spatial_shapes=shapes, n_points=n_points, loc_dtype=coord_dtype, aw_dtype=coord_dtype)


@pytest.mark.parametrize("shapes, n_points", _MODEL_CALLS + [(_SMALL, 1), (_SMALL, 2), (((60, 512),), 4)])
def test_plan_buffers_do_not_overlap_and_stay_in_the_budget(shapes, n_points):
    sb_plan = sg._sb_plan(len(shapes), n_points, "float32", "float32", sg._TRN3_SBUF_BYTES, shapes)
    assert sb_plan.fits
    spans = [(b.address, b.address + b.copies * b.copy_bytes) for b in sb_plan.buffers]
    spans += [(a, a + sg._aligned(n * 4)) for a, n in zip(sb_plan.plane_addresses, sb_plan.plane_elements, strict=True)]
    spans.sort()
    assert spans[0][0] == 0 and spans[-1][1] <= sg._TRN3_SBUF_BYTES
    assert all(end <= start for (_, end), (start, _) in zip(spans, spans[1:], strict=False))
    assert all(start % sg._ALIGN == 0 for start, _ in spans)
    assert sb_plan.work_bytes == max(end for start, end in spans if start < min(sb_plan.plane_addresses))


def test_planes_pad_two_pixels_before_and_one_after_each_axis_then_a_nan_block():
    # (H + 4) x (W + 3) + 1: a sample clamped to -1.5 or size + 0.5 has both corners in the padding; then W + 5 NaN
    # pixels, the corners of a sample at the block's first pixel.
    sb_plan = sg._sb_plan(2, 4, "float16", "float16", sg._TRN3_SBUF_BYTES, ((13, 9), (1, 1)))
    assert sb_plan.plane_elements == (17 * 12 + 1 + 14, 5 * 4 + 1 + 6)
    assert sg._nan_block_start(13, 9) == 17 * 12 + 1


@pytest.mark.parametrize("coord_dtype", ["float16", "float32"])
def test_one_200x200_level_fits_from_2_points(coord_dtype):
    # 1 point packs 8 queries per row, whose work buffers leave too little SBUF for the plane.
    fits = [
        _supported(n_points=n_points, spatial_shapes=((200, 200),), loc_dtype=coord_dtype, aw_dtype=coord_dtype)
        for n_points in sg._POINTS
    ]
    assert fits == [False, True, True, True]


@pytest.mark.parametrize(
    "changes",
    [
        {"n_heads": 16, "c_head": 16},
        {"c_head": 64},
        {"value_dtype": "float32"},
        {"value_dtype": "float16"},
        {"loc_dtype": "int32"},
        {"n_points": 3},
        {"n_points": 16},
        {"value_layout": "BNLC"},
        {"sampling_locations_layout": "B2QHLP"},
        {"align_corners": True},
        {"padding_mode": "border"},
        {"spatial_shapes": ((4, 513),)},
        {"spatial_shapes": ((0, 10),)},
        {"spatial_shapes": ()},
        {"spatial_shapes": ((232, 232),)},
        {"spatial_shapes": ((200, 200), (50, 50))},
    ],
    ids=[
        "16_heads",
        "64_channels",
        "float32_values",
        "float16_values",
        "int32_locations",
        "points_3",
        "points_16",
        "bnlc",
        "b2qhlp",
        "align_corners",
        "border",
        "wide_level",
        "empty_level",
        "no_level",
        "too_large",
        "too_large_together",
    ],
)
def test_rejected(changes):
    assert not _supported(**changes)


def test_padded_plane_limit_is_the_uint16_offsets():
    # With SBUF out of the way, the largest padded plane an offset reaches is 2^16 elements.
    fits = ((122, 512),)  # (122 + 4) * 515 + 1 + 517 = 65408
    over = ((123, 512),)  # 65923
    _, _, reason = sg._support(
        8, 32, 4, fits, "bfloat16", "float16", "float16", "BLNC", "BQHLP2", False, "zeros", 1 << 30
    )
    assert reason is None
    _, sb_plan, reason = sg._support(
        8, 32, 4, over, "bfloat16", "float16", "float16", "BLNC", "BQHLP2", False, "zeros", 1 << 30
    )
    assert sb_plan is None and "uint16 offsets" in reason


def test_sbuf_budget_is_a_parameter():
    assert _supported(spatial_shapes=((150, 150),))
    assert not _supported(spatial_shapes=((150, 150),), sbuf_bytes=sg._TRN3_SBUF_BYTES // 2)
