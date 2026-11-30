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


"""Host tests of ms_deformable_attention's kernel selection (_select_msda_backend) and of its extra-backend hook."""

import dataclasses

import pytest
from nkilib_src.nkilib.experimental.deformable_attention import ms_deformable_attention as msda

_SMALL = ((50, 45), (25, 21), (13, 9), (5, 7))

# The library test's fast shape: 8 heads x 32 channels, 4 small levels, 8 points, zeros padding.
_BASE = msda._MsdaCall(
    B=2,
    N_q=256,
    N_h=8,
    C_h=32,
    N_p=8,
    spatial_shapes=_SMALL,
    value_layout="BLNC",
    sampling_locations_layout="BQHLP2",
    align_corners=False,
    padding_mode="zeros",
    value_dtype="bfloat16",
    loc_dtype="float16",
    aw_dtype="float16",
    lnc=1,
    target="trn2",
)


def _with(**changes) -> msda._MsdaCall:
    return dataclasses.replace(_BASE, **changes)


def _fp32(**changes):
    return _with(value_dtype="float32", loc_dtype="float32", aw_dtype="float32", **changes)


def _route(call: msda._MsdaCall) -> str:
    """The kernel ms_deformable_attention picks: no extra backend allowed."""
    return msda._select_msda_backend(call, None)


needs_quad = pytest.mark.skipif(
    not msda._MSDA_QUAD_NKI_SUPPORTED, reason="ms_deformable_attention_quad needs nki 0.7.0"
)


@pytest.mark.parametrize("target", ["other"])
def test_other_targets_run_indirect(target):
    assert _route(_with(target=target)) == "indirect"


@needs_quad
def test_many_samples_per_pixel_run_quad():
    call = _with(B=1, N_q=5000, spatial_shapes=((32, 64),))
    assert call.samples_per_pixel >= msda._QUAD_MIN_SAMPLES_PER_PIXEL
    assert _route(call) == "quad"


@needs_quad
@pytest.mark.parametrize("lnc", [1, 2])
def test_fp32_sbuf_levels_run_quad(lnc):
    assert _route(_fp32(B=1, N_q=1250, spatial_shapes=((50, 50),) * 4, lnc=lnc)) == "quad"


@needs_quad
def test_fp32_never_routes_to_indirect_when_quad_runs():
    # The indirect kernel's default gather does not run float32 values; a sparse call that would take it in bfloat16.
    call = _fp32(B=1, N_q=100, N_h=1, C_h=64, N_p=1, spatial_shapes=((57, 100),))
    assert _route(call) == "quad"


@needs_quad
def test_border_padding_runs_quad():
    assert _route(_with(padding_mode="border")) == "quad"


@needs_quad
def test_quad_rejects():
    assert not msda._quad_supports(_with(padding_mode="reflection"))
    assert not msda._quad_supports(_with(N_p=32))  # N_h * N_p > 128
    assert not msda._quad_supports(_with(C_h=128))  # does not fit SBUF
    assert not msda._quad_supports(_with(target="other"))


@needs_quad
@pytest.mark.parametrize(
    "changes",
    [{"C_h": 128}, {"N_h": 16, "C_h": 128, "N_p": 4}, {"C_h": 256, "N_p": 4}, {"N_h": 4, "C_h": 256}],
    ids=["8x128_p8", "16x128_p4", "8x256_p4", "4x256_p8"],
)
def test_trn3_plans_quad_with_trn2_sbuf(changes):
    # trn3's larger SBUF would fit quad's buffers for these wide heads, which quad was not measured on: trn3 keeps them
    # on the indirect kernel, as trn2 does.
    call = _with(**changes)
    trn3 = dataclasses.replace(call, target="trn3")
    assert not msda._quad_supports(call) and not msda._quad_supports(trn3)
    assert _route(trn3) == _route(call) == "indirect"


@needs_quad
@pytest.mark.parametrize("target", ["trn2", "trn3"])
def test_trn3_routes_like_trn2_outside_the_sbuf_gather_kernel(target):
    calls = [
        _with(padding_mode="border"),
        _with(B=1, N_q=2048, N_h=1, C_h=256, N_p=1, spatial_shapes=((57, 100),)),
        _with(N_p=16),
        _with(sampling_locations_layout="B2QHLP"),
        _fp32(),
    ]
    assert not any(msda._sbuf_gather_supports(dataclasses.replace(c, target="trn3")) for c in calls)
    assert [_route(dataclasses.replace(c, target=target)) for c in calls] == [_route(c) for c in calls]


@needs_quad
@pytest.mark.parametrize("target", ["trn2", "trn3"])
@pytest.mark.parametrize("n_heads, c_head, n_points", [(8, 128, 4), (8, 96, 8), (16, 96, 4), (4, 128, 8), (16, 128, 2)])
def test_heads_wider_than_measured_stay_on_indirect(target, n_heads, c_head, n_points):
    # Quad runs these but was not measured on heads wider than _QUAD_MAX_HEAD_CHANNELS.
    call = _with(B=1, N_q=1250, N_h=n_heads, C_h=c_head, N_p=n_points, spatial_shapes=((50, 50),) * 4, target=target)
    assert msda._quad_supports(call)
    assert _route(call) == "indirect"


@needs_quad
def test_float32_wide_heads_still_run_quad():
    # The indirect kernel does not run float32 values, so quad takes them however wide the heads.
    assert _route(_fp32(B=1, N_q=1250, C_h=128, N_p=4, spatial_shapes=((50, 50),) * 4)) == "quad"


def test_few_samples_per_query_run_indirect():
    assert _route(_with(B=1, N_q=2048, N_h=1, C_h=256, N_p=1, spatial_shapes=((57, 100),))) == "indirect"


def test_without_quad_nki_never_quad(monkeypatch):
    monkeypatch.setattr(msda, "_MSDA_QUAD_NKI_SUPPORTED", False)
    assert _route(_with(padding_mode="border")) == "indirect"


@needs_quad
def test_one_large_level_with_8_points_runs_quad_at_lnc2():
    assert _route(_with(B=1, N_q=900, spatial_shapes=((200, 200),), lnc=2)) == "quad"


@pytest.mark.parametrize("lnc", [1, 2])
def test_tuned_indirect_gather_options_run_indirect(lnc):
    # max_indices_per_indirect / gather_method apply to the indirect kernel only: a caller who sets them gets it.
    call = dataclasses.replace(_with(lnc=lnc), indirect_options=True)
    assert msda._select_msda_backend(call, "extra") == "indirect"


# The extra-backend hook, with a stand-in backend.


@pytest.fixture
def fake_backend(monkeypatch):
    """A registered stand-in backend that prefers every call, accepts every fit, and records its fit calls."""
    calls = []

    def fits(*tensors, **kwargs):
        calls.append(kwargs)
        return True

    backend = msda._Backend(name="fake", prefers=lambda call, builtin: True, fits=fits, kernel=lambda *a, **k: None)
    monkeypatch.setattr(msda, "_BACKENDS", {})
    msda._register_backend(backend)
    return calls


_ROUTED_ARGS = {"value_layout": "BLNC", "sampling_locations_layout": "BQHLP2", "align_corners": False}


def test_extra_backend_needs_to_be_allowed(fake_backend):
    assert msda._extra_backend(_BASE, "quad", (), (), _ROUTED_ARGS) is None
    assert fake_backend == []


def test_allowed_extra_backend_is_checked_against_trn2_sbuf(fake_backend):
    assert (
        msda._extra_backend(dataclasses.replace(_BASE, target="trn3", lnc=2), "quad", ("fake",), (), _ROUTED_ARGS)
        == "fake"
    )
    assert fake_backend == [{**_ROUTED_ARGS, "lnc": 2, "sbuf_bytes": msda._TRN2_SBUF_BYTES}]


def test_extra_backend_skips_other_targets(fake_backend):
    assert msda._extra_backend(_with(target="other"), "indirect", ("fake",), (), _ROUTED_ARGS) is None
    assert fake_backend == []


def test_tuned_indirect_gather_options_beat_an_extra_backend():
    # The kernel does not ask extra backends about such calls; the selector sends them to the indirect kernel anyway.
    call = dataclasses.replace(_BASE, indirect_options=True)
    assert msda._select_msda_backend(call, "fake", "quad") == "indirect"


def test_extra_backends_are_not_asked_about_tuned_indirect_calls(monkeypatch):
    asked = []

    def prefers(call, builtin) -> bool:
        asked.append("prefers")
        return True

    def fits(*tensors, **kwargs) -> bool:
        asked.append("fits")
        return True

    backend = msda._Backend(name="fake", prefers=prefers, fits=fits, kernel=lambda *a, **k: None)
    monkeypatch.setattr(msda, "_BACKENDS", {"fake": backend})
    call = dataclasses.replace(_BASE, indirect_options=True)
    assert msda._pick(call, ("fake",), (), _ROUTED_ARGS) == "indirect"
    assert asked == []
    assert msda._pick(_BASE, ("fake",), (), _ROUTED_ARGS) == "fake"
    assert asked == ["prefers", "fits"]


def test_preferred_extra_backend_that_does_not_fit_falls_back_to_the_routers_pick(monkeypatch):
    asked = []

    def fits(*tensors, **kwargs) -> bool:
        asked.append(kwargs)
        return False

    backend = msda._Backend(name="fake", prefers=lambda call, builtin: True, fits=fits, kernel=lambda *a, **k: None)
    monkeypatch.setattr(msda, "_BACKENDS", {"fake": backend})
    builtin = msda._builtin_backend(_BASE)
    extra = msda._extra_backend(_BASE, builtin, ("fake",), (), _ROUTED_ARGS)
    assert extra is None and len(asked) == 1
    assert msda._select_msda_backend(_BASE, extra, builtin) == builtin


def test_extra_backend_fit_is_asked_only_when_preferred(monkeypatch):
    asked = []

    def fits(*tensors, **kwargs) -> bool:
        asked.append(kwargs)
        return True

    backend = msda._Backend(name="fake", prefers=lambda call, builtin: False, fits=fits, kernel=lambda *a, **k: None)
    monkeypatch.setattr(msda, "_BACKENDS", {"fake": backend})
    assert msda._extra_backend(_BASE, "quad", ("fake",), (), _ROUTED_ARGS) is None
    assert asked == []


def test_unregistered_allowed_name_is_ignored(monkeypatch):
    monkeypatch.setattr(msda, "_BACKENDS", {})
    assert msda._extra_backend(_BASE, "quad", ("absent",), (), _ROUTED_ARGS) is None


def test_selected_extra_backend_wins_over_quad():
    assert msda._select_msda_backend(_with(padding_mode="border"), "fake") == "fake"


@needs_quad
@pytest.mark.parametrize("lnc", [1, 2])
def test_one_tile_single_level_stays_on_indirect_at_few_samples_per_pixel(lnc):
    # 900 queries over one 200 x 200 level at 4 points (0.09 per pixel): one query tile of the indirect kernel.
    assert _route(_with(B=1, N_q=900, N_p=4, spatial_shapes=((200, 200),), lnc=lnc)) == "indirect"


@needs_quad
@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("B", [1, 3])
def test_past_one_query_tile_quad_wins_from_a_tenth_of_a_sample_per_pixel(lnc, B):
    # 1200 queries over one 200 x 200 level at 4 points (0.12 per pixel): two query tiles of the indirect kernel.
    call = _with(B=B, N_q=1200, N_p=4, spatial_shapes=((200, 200),), lnc=lnc)
    assert call.N_q > msda._INDIRECT_ONE_TILE_QUERIES and call.samples_per_pixel >= msda._QUAD_MIN_SAMPLES_PER_PIXEL
    assert _route(call) == "quad"


@needs_quad
@pytest.mark.parametrize("target", ["trn2", "trn3"])
def test_one_level_at_lnc2_without_a_batch_split_runs_indirect_at_few_samples_per_pixel(target):
    # One 200 x 200 level at 4 points: N_q = 10000 x samples per pixel (rule 1).
    limit = msda._ONE_LEVEL_LNC2_MIN_SAMPLES_PER_PIXEL
    below = _with(B=1, N_q=int(10000 * limit) - 1, N_p=4, spatial_shapes=((200, 200),), lnc=2, target=target)
    above = dataclasses.replace(below, N_q=int(10000 * limit) + 1)
    assert below.samples_per_pixel < limit <= above.samples_per_pixel
    assert _route(below) == "indirect"
    assert _route(above) == ("sbuf_gather" if target == "trn3" else "quad")
    # Not at LNC=1, not when LNC=2 splits the batches, not over several levels
    assert _route(dataclasses.replace(below, lnc=1)) != "indirect" or target == "trn2"
    assert _route(dataclasses.replace(below, B=2)) != "indirect" or target == "trn2"
    multi = dataclasses.replace(below, N_q=200, spatial_shapes=((100, 100), (100, 100)))
    assert multi.samples_per_pixel < limit
    assert _route(multi) == ("sbuf_gather" if target == "trn3" else "indirect")


@needs_quad
def test_one_tile_single_level_crossover():
    # 900 queries on one 150 x 150 level at 4 points: 0.16 per pixel (rule 4). Quad at LNC=1 and where LNC=2 splits
    # the batches. At LNC=2 without a batch split each program builds the whole scratch: the indirect kernel keeps
    # 4-point calls up to a whole tile (1024 queries, 0.18 per pixel), while 8-point calls go to quad from 0.12.
    call = _with(B=1, N_q=900, N_p=4, spatial_shapes=((150, 150),))
    assert (
        msda._QUAD_MIN_SAMPLES_PER_PIXEL_ONE_TILE
        <= call.samples_per_pixel
        < msda._QUAD_MIN_SAMPLES_PER_PIXEL_ONE_TILE_LNC2
    )
    assert _route(dataclasses.replace(call, lnc=1)) == "quad"
    assert _route(dataclasses.replace(call, B=2, lnc=2)) == "quad"
    for n_queries in (900, 1024):
        assert _route(dataclasses.replace(call, N_q=n_queries, lnc=2)) == "indirect"
    denser = dataclasses.replace(call, spatial_shapes=((120, 120),), lnc=2)  # 0.25 per pixel
    assert denser.samples_per_pixel >= msda._QUAD_MIN_SAMPLES_PER_PIXEL_ONE_TILE_LNC2
    assert _route(denser) == "quad"
    eight_points = _with(B=1, N_q=600, N_p=8, spatial_shapes=((200, 200),), lnc=2)  # 0.12 per pixel
    assert eight_points.N_h * eight_points.N_p == msda._QUAD_DENSE_SAMPLES_PER_QUERY
    assert _route(eight_points) == "quad"
    sparse = dataclasses.replace(call, N_q=600)  # 0.11 per pixel
    assert sparse.samples_per_pixel < msda._QUAD_MIN_SAMPLES_PER_PIXEL_ONE_TILE
    assert _route(sparse) == "indirect"


@needs_quad
@pytest.mark.parametrize(
    "changes, kernel",
    [
        ({"B": 1, "N_q": 300, "N_p": 2, "spatial_shapes": ((100, 134), (50, 67), (25, 34), (13, 17))}, "quad"),
        ({"B": 1, "N_q": 5000, "N_p": 2, "spatial_shapes": ((64, 112),)}, "quad"),
        ({"B": 1, "N_q": 900, "N_p": 2, "spatial_shapes": ((50, 50),)}, "indirect"),
        ({"B": 1, "N_q": 900, "N_p": 1, "spatial_shapes": ((50, 50),)}, "indirect"),
    ],
    ids=["2_points_4_levels", "2_points_past_one_tile", "2_points_one_tile", "1_point"],
)
def test_two_points_run_quad_unless_their_queries_fit_one_indirect_tile(changes, kernel):
    assert _route(_with(**changes)) == kernel


def test_sbuf_gather_runs_on_trn3_only():
    for target in ("trn2", "other"):
        assert not msda._sbuf_gather_supports(_with(target=target))
    assert msda._sbuf_gather_supports(_with(target="trn3"))


@pytest.mark.parametrize(
    "changes, supported",
    [
        ({}, True),
        ({"N_p": 4}, True),
        ({"N_p": 16}, False),
        ({"N_h": 16, "C_h": 16}, False),
        ({"value_dtype": "float32", "loc_dtype": "float32", "aw_dtype": "float32"}, False),
        ({"padding_mode": "border"}, False),
        ({"align_corners": True}, False),
        ({"value_layout": "BNLC"}, False),
        ({"sampling_locations_layout": "B2QHLP"}, False),
        ({"spatial_shapes": ((232, 232),)}, False),
        ({"spatial_shapes": ((4, 513),)}, False),
    ],
    ids=["base", "points_4", "points_16", "16_heads", "fp32", "border", "align", "bnlc", "b2qhlp", "large", "wide"],
)
def test_sbuf_gather_supports(changes, supported):
    assert msda._sbuf_gather_supports(_with(target="trn3", **changes)) is supported


@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize(
    "B, N_q, N_p, shapes",
    [
        (6, 768, 8, ((116, 200), (58, 100), (29, 50), (15, 25))),
        (2, 40000, 4, ((200, 200),)),
        (2, 2500, 4, ((50, 50),)),
        (1, 900, 4, ((50, 50),)),
        (1, 17821, 4, ((100, 134), (50, 67), (25, 34), (13, 17))),
        (1, 300, 4, ((100, 134), (50, 67), (25, 34), (13, 17))),
    ],
    ids=["bev_base_sca", "bev_base_tsa", "bev_tiny_tsa", "bev_tiny_decoder", "ddetr_encoder", "ddetr_decoder"],
)
def test_trn3_model_calls_run_the_sbuf_gather_kernel(lnc, B, N_q, N_p, shapes):
    assert _route(_with(B=B, N_q=N_q, N_p=N_p, spatial_shapes=shapes, target="trn3", lnc=lnc)) == "sbuf_gather"


@pytest.mark.parametrize("lnc", [1, 2])
def test_tuned_indirect_gather_options_beat_the_sbuf_gather_kernel(lnc):
    assert _route(dataclasses.replace(_with(target="trn3", lnc=lnc), indirect_options=True)) == "indirect"


def test_an_allowed_extra_backend_comes_before_the_sbuf_gather_kernel():
    assert msda._select_msda_backend(_with(target="trn3"), "fake") == "fake"


def test_extra_backend_is_asked_with_the_routers_own_pick(monkeypatch):
    seen = []

    def prefers(call, builtin):
        seen.append(builtin)
        return False

    backend = msda._Backend(name="fake", prefers=prefers, fits=lambda *a, **k: True, kernel=lambda *a, **k: None)
    monkeypatch.setitem(msda._BACKENDS, "fake", backend)
    for call in (_with(), _with(target="trn3"), _with(B=1, N_q=900, N_p=1, spatial_shapes=((50, 50),))):
        seen.clear()
        builtin = msda._builtin_backend(call)
        assert msda._extra_backend(call, builtin, ("fake",), (), _ROUTED_ARGS) is None
        assert seen == [builtin]
    assert msda._builtin_backend(_with(target="trn3")) == "sbuf_gather"
