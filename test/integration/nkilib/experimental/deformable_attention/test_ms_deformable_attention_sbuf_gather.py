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

"""Tests for the trn3 SBUF-gather multi-scale deformable attention kernel using UnitTestFramework."""

from typing import Any, final

import ml_dtypes
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
from nkilib.experimental.deformable_attention.ms_deformable_attention_sbuf_gather import (
    ms_deformable_attention_sbuf_gather,
    sbuf_gather_supported,
)
from nkilib.experimental.deformable_attention.ms_deformable_attention_sbuf_gather_torch import (
    ms_deformable_attention_sbuf_gather_torch_ref,
)

from test.integration.nkilib.experimental.deformable_attention.test_ms_deformable_attention_quad import (
    _as_array,
    _msda_comparator,
    generate_msda_inputs,
)
from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

_BEV_BASE = [(116, 200), (58, 100), (29, 50), (15, 25)]  # BEVFormer-base camera features, 900 x 1600 images
_DDETR = [(100, 134), (50, 67), (25, 34), (13, 17)]  # Deformable DETR, strides 8 to 64 of an 800 x 1067 image
_SMALL = [(50, 45), (25, 21), (13, 9), (5, 7)]
_DDETR_PIXELS = sum(h * w for h, w in _DDETR)
_LOC_DTYPES = {"float16": np.float16, "bfloat16": ml_dtypes.bfloat16, "float32": np.float32}

# fmt: off
MSDA_SBUF_GATHER_PARAM_NAMES = "batch, n_queries, n_points, spatial_shapes, loc_dtype, margin, lnc"
MSDA_SBUF_GATHER_PARAMS = [
    # Model calls, 8 heads x 32 channels: BEVFormer tiny / small / base (spatial cross-attention, temporal
    # self-attention, decoder), Deformable DETR encoder and decoder
    pytest.param(6, 640, 8, [(15, 25)], "float16", 0.0, 2, id="bev_tiny_sca"),
    pytest.param(2, 2500, 4, [(50, 50)], "float16", 0.0, 2, id="bev_tiny_tsa"),
    pytest.param(1, 900, 4, [(50, 50)], "float16", 0.0, 1, id="bev_tiny_decoder"),
    pytest.param(6, 7500, 8, [(23, 40)], "float16", 0.0, 2, id="bev_small_sca"),
    pytest.param(2, 22500, 4, [(150, 150)], "float16", 0.0, 2, id="bev_small_tsa"),
    pytest.param(1, 900, 4, [(150, 150)], "float16", 0.0, 1, id="bev_small_decoder"),
    pytest.param(6, 768, 8, _BEV_BASE, "float16", 0.0, 2, id="bev_base_sca"),
    pytest.param(2, 40000, 4, [(200, 200)], "float16", 0.0, 2, id="bev_base_tsa"),
    pytest.param(1, 900, 4, [(200, 200)], "float16", 0.0, 2, id="bev_base_decoder"),
    pytest.param(1, _DDETR_PIXELS, 4, _DDETR, "float16", 0.0, 2, id="ddetr_encoder"),
    pytest.param(1, 300, 4, _DDETR, "float16", 0.0, 1, id="ddetr_decoder"),
    # Points per level and queries per row: 1, 2 and 8 points (8, 4 and 1 queries per row; 4 points above, 2)
    pytest.param(2, 256, 1, _SMALL, "float16", 0.0, 1, id="points_1"),
    pytest.param(2, 256, 2, _SMALL, "float16", 0.0, 1, id="points_2"),
    pytest.param(2, 256, 8, _SMALL, "float16", 0.0, 1, id="points_8", marks=pytest.mark.fast),
    # A short last query tile; corners outside the levels (zeros); location and weight dtypes
    pytest.param(1, 263, 8, _SMALL, "float16", 0.5, 1, id="tail_and_outside"),
    pytest.param(1, 300, 4, _SMALL, "float32", 0.2, 1, id="float32_locations"),
    pytest.param(1, 300, 4, _SMALL, "bfloat16", 0.2, 1, id="bfloat16_locations"),
    # LNC=2: batches split (even B) or query tiles split (odd B), including one tile that leaves a program idle
    pytest.param(2, 256, 4, _SMALL, "float16", 0.0, 2, id="lnc2_batches"),
    pytest.param(1, 3000, 8, _SMALL, "float16", 0.0, 2, id="lnc2_query_tiles"),
    # A partial last query row (2 queries per row, odd N_q), query tiles split between the LNC=2 programs with the last
    # one short, and one tile at LNC=2
    pytest.param(1, 263, 4, _SMALL, "float16", 0.1, 1, id="partial_row"),
    pytest.param(1, 600, 8, _SMALL, "float16", 0.1, 2, id="lnc2_tiles_split"),
    pytest.param(1, 256, 4, _SMALL, "float16", 0.0, 2, id="lnc2_one_tile", marks=pytest.mark.fast),
    # One query: a query tile shorter than one query row, a relayout without remainder pixels, a single (tile, level)
    pytest.param(1, 1, 4, [(16, 64)], "float16", 0.2, 1, id="one_query", marks=pytest.mark.fast),
    pytest.param(3, 100, 8, [(50, 45)], "float16", 0.1, 2, id="lnc2_odd_batch_one_tile"),
    # Degenerate and boundary levels: 1 x 1, one row, one column, the widest level, five levels
    pytest.param(1, 256, 4, [(1, 1), (1, 37), (29, 1)], "float16", 0.2, 1, id="degenerate_levels"),
    pytest.param(1, 512, 4, [(60, 512)], "float16", 0.0, 1, id="widest_level"),
    pytest.param(1, 512, 2, _SMALL + [(3, 3)], "float16", 0.0, 1, id="five_levels"),
]

# Calls the kernel rejects while tracing: (n_heads, c_head, n_points, spatial_shapes, dtype, value_layout,
# sampling_locations_layout, align_corners, padding_mode, expected error fragment)
MSDA_SBUF_GATHER_REJECTED = [
    pytest.param(16, 16, 4, _SMALL, nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", "8 heads of 32 bfloat16", id="16_heads", marks=pytest.mark.fast),
    pytest.param(8, 64, 4, _SMALL, nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", "8 heads of 32 bfloat16", id="64_channels"),
    pytest.param(8, 32, 4, _SMALL, nl.float32, "BLNC", "BQHLP2", False, "zeros", "8 heads of 32 bfloat16", id="float32_values"),
    pytest.param(8, 32, 3, _SMALL, nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", "N_p must be 1, 2, 4 or 8", id="points_3"),
    pytest.param(8, 32, 16, _SMALL, nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", "N_p must be 1, 2, 4 or 8", id="points_16"),
    pytest.param(8, 32, 4, _SMALL, nl.bfloat16, "BNLC", "BQHLP2", False, "zeros", "BLNC values and BQHLP2", id="bnlc"),
    pytest.param(8, 32, 4, _SMALL, nl.bfloat16, "BLNC", "B2QHLP", False, "zeros", "BLNC values and BQHLP2", id="b2qhlp"),
    pytest.param(8, 32, 4, _SMALL, nl.bfloat16, "BLNC", "BQHLP2", True, "zeros", "align_corners=False only", id="align_corners"),
    pytest.param(8, 32, 4, _SMALL, nl.bfloat16, "BLNC", "BQHLP2", False, "border", "zeros padding", id="border"),
    pytest.param(8, 32, 4, [(4, 513)], nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", "512 pixels wide", id="wide_level"),
    pytest.param(8, 32, 4, [(232, 232)], nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", "do not fit", id="too_large", marks=pytest.mark.fast),
]
# fmt: on


def _inputs(
    batch, n_queries, n_heads, c_head, n_points, spatial_shapes, dtype, value_layout, loc_layout, margin, loc_dtype
):
    value, shapes, starts, loc, aw = generate_msda_inputs(
        batch,
        n_queries,
        n_heads,
        c_head,
        len(spatial_shapes),
        n_points,
        spatial_shapes,
        dtype,
        value_layout,
        loc_layout,
        margin,
        seed=batch * 131 + n_queries * 7 + n_points,
    )
    if loc_dtype is not None:
        loc, aw = loc.astype(_LOC_DTYPES[loc_dtype]), aw.astype(_LOC_DTYPES[loc_dtype])
    return value, shapes, starts, loc, aw


def _reference_f64(value, spatial_shapes, level_start_index, sampling_locations, attention_weights) -> np.ndarray:
    """Float64 BLNC / BQHLP2 / zeros / align_corners=False reference for non-finite inputs, vectorized: corners outside
    a level are skipped (never read), corners inside contribute weight * value as in ms_deformable_attention_torch_ref
    (so 0 * inf is NaN there), and a NaN or infinite location makes its head's output NaN (the loop reference cannot
    convert it to a pixel index)."""
    v = np.asarray(value, dtype=np.float64)
    loc = np.asarray(sampling_locations, dtype=np.float64)
    aw = np.asarray(attention_weights, dtype=np.float64)
    B, _, N_h, C_h = v.shape
    out = np.zeros((B, loc.shape[1], N_h, C_h))
    b = np.arange(B)[:, None, None, None]
    h = np.arange(N_h)[None, None, :, None]
    with np.errstate(invalid="ignore"):
        for level, (H, W) in enumerate(spatial_shapes):
            start = level_start_index[level]
            x = loc[:, :, :, level, :, 0] * W - 0.5
            y = loc[:, :, :, level, :, 1] * H - 0.5
            finite = np.isfinite(x) & np.isfinite(y)
            x0 = np.floor(np.where(finite, x, 0.0))
            y0 = np.floor(np.where(finite, y, 0.0))
            for dy in range(2):
                for dx in range(2):
                    xi, yi = x0 + dx, y0 + dy
                    w = (1 - np.abs(x - xi)) * (1 - np.abs(y - yi)) * aw[:, :, :, level]
                    inside = finite & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
                    pos = (np.clip(yi, 0, H - 1) * W + np.clip(xi, 0, W - 1)).astype(np.int64)
                    corner = v[b, start + pos, h] * w[..., None]  # (B, N_q, N_h, N_p, C_h)
                    out += np.where(inside[..., None], corner, 0.0).sum(axis=3)
            out[~finite.all(axis=3)] = np.nan
    return out.reshape(B, loc.shape[1], N_h * C_h)


def _reference_torch_ref(
    value,
    spatial_shapes,
    level_start_index,
    sampling_locations,
    attention_weights,
    value_layout="BLNC",
    sampling_locations_layout="BQHLP2",
    align_corners=False,
    padding_mode="zeros",
):
    """_reference_f64 in the framework's torch-reference form."""
    out = _reference_f64(
        value.double().numpy(), spatial_shapes, level_start_index, sampling_locations.double().numpy(),
        attention_weights.double().numpy(),
    )  # fmt: skip
    return {"output": torch.from_numpy(out).to(value.dtype)}


def _nonfinite_comparator(inputs):
    """The output must be non-finite exactly where _reference_f64 is, and within the bfloat16 bar elsewhere."""

    def comparator(golden, output_tensors):
        ref = _reference_f64(
            inputs["value"].astype(np.float32),
            inputs["spatial_shapes"],
            inputs["level_start_index"],
            inputs["sampling_locations"].astype(np.float32),
            inputs["attention_weights"].astype(np.float32),
        )
        finite = np.isfinite(ref)
        bar = 2.0**-7 * max(1.0, float(np.abs(ref[finite]).max()))

        class _Out(CustomValidator):
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                out = _as_array(inference_output, np.dtype(nl.bfloat16), ref.shape).astype(np.float64)
                same_finiteness = bool((np.isfinite(out) == finite).all())
                err = float(np.abs(out[finite] - ref[finite]).max())
                self._print_with_log(
                    f"output: max |out - ref| on finite = {err:.3e} (bar {bar:.3e}), non-finite where the reference "
                    f"is: {same_finiteness} ({int((~finite).sum())} elements)"
                )
                return same_finiteness and err <= bar

        return {"output": CustomValidatorWithOutputTensorData(validator=_Out, output_ndarray=output_tensors["output"])}

    return comparator


_TRN3_ONLY = pytest.mark.platforms(exclude=[Platforms.TRN1, Platforms.TRN2])


@pytest_test_metadata(name="MS Deformable Attention SBUF Gather")
@pytest_marks(["deformable_attention", "ms_deform_attn"])
@final
class TestMSDeformableAttentionSbufGather:
    """Test class for the trn3 SBUF-gather multi-scale deformable attention kernel."""

    def _run(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch,
        n_queries,
        n_points,
        spatial_shapes,
        margin=0.0,
        lnc=1,
        loc_dtype=None,
        n_heads=8,
        c_head=32,
        dtype=nl.bfloat16,
        value_layout="BLNC",
        sampling_locations_layout="BQHLP2",
        align_corners=False,
        padding_mode="zeros",
        alter=None,
        comparator=_msda_comparator,
        torch_ref=ms_deformable_attention_sbuf_gather_torch_ref,
    ) -> None:
        """Run one call against the float64 reference (alter, if given, edits the generated kernel arguments)."""
        inputs = {}

        def input_generator(test_config):
            value, shapes, starts, loc, aw = _inputs(
                batch,
                n_queries,
                n_heads,
                c_head,
                n_points,
                spatial_shapes,
                dtype,
                value_layout,
                sampling_locations_layout,
                margin,
                loc_dtype,
            )
            args = {
                "value": value,
                "spatial_shapes": shapes,
                "level_start_index": starts,
                "sampling_locations": loc,
                "attention_weights": aw,
                "value_layout": value_layout,
                "sampling_locations_layout": sampling_locations_layout,
                "align_corners": align_corners,
                "padding_mode": padding_mode,
            }
            if alter is not None:
                alter(args)
            inputs.update(args, dtype=np.dtype(dtype))
            return args

        def output_tensors(kernel_input):
            return {"output": np.zeros((batch, n_queries, n_heads * c_head), dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=ms_deformable_attention_sbuf_gather,
            torch_ref=torch_ref_wrapper(torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            custom_comparator=comparator(inputs),
        )

    @_TRN3_ONLY
    @pytest.mark.parametrize(MSDA_SBUF_GATHER_PARAM_NAMES, MSDA_SBUF_GATHER_PARAMS)
    def test_ms_deformable_attention_sbuf_gather(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch,
        n_queries,
        n_points,
        spatial_shapes,
        loc_dtype,
        margin,
        lnc,
    ) -> None:
        """Model calls and the kernel's own paths against the float64 reference."""
        assert sbuf_gather_supported(8, 32, n_points, spatial_shapes, "bfloat16", loc_dtype, loc_dtype)
        self._run(
            test_manager, platform_target, batch, n_queries, n_points, spatial_shapes, margin, lnc, loc_dtype=loc_dtype
        )

    @_TRN3_ONLY
    def test_ms_deformable_attention_sbuf_gather_nonfinite_values(
        self, test_manager: Orchestrator, platform_target: Platforms
    ) -> None:
        """inf and NaN in odd channels stay in their own channel: the gather copies the packed pairs unchanged."""

        def plant(args):
            value = args["value"].astype(np.float32)
            rng = np.random.default_rng(3)
            hit = rng.random(value.shape[:3]) < 0.02  # (batch, pixel, head)
            specials = np.array([np.inf, -np.inf, np.nan], dtype=np.float32)[rng.integers(0, 3, size=value.shape[:3])]
            odd = value[..., 1::2]
            odd[hit] = specials[hit][:, None]
            value[..., 1::2] = odd
            args["value"] = value.astype(args["value"].dtype)

        self._run(
            test_manager,
            platform_target,
            1,
            900,
            4,
            [(50, 50)],
            alter=plant,
            comparator=_nonfinite_comparator,
            torch_ref=_reference_torch_ref,
        )

    @_TRN3_ONLY
    def test_ms_deformable_attention_sbuf_gather_reads_padding_past_the_edges(
        self, test_manager: Orchestrator, platform_target: Platforms
    ) -> None:
        """One 13 x 9 level whose column 0 is +inf, and one sample 3 pixels left of it: both of that sample's corners
        read padding, so its query stays finite, as in the reference."""

        def plant(args):
            value = args["value"].astype(np.float32)
            value[:, 0:117:9] = np.inf  # column 0 of the 13 x 9 level, every head and channel
            args["value"] = value.astype(args["value"].dtype)
            loc = args["sampling_locations"].astype(np.float32)
            loc[:, :, :, :, :, 0] = np.clip(loc[:, :, :, :, :, 0], 2.0 / 9, 1.0)  # the others clear of column 0
            loc[0, 0, :, 0, :, 0] = (-3.0 + 0.5) / 9  # x = -3 pixels
            args["sampling_locations"] = loc.astype(args["sampling_locations"].dtype)

        self._run(
            test_manager, platform_target, 1, 256, 8, [(13, 9)], loc_dtype="float32", alter=plant,
            comparator=_nonfinite_comparator, torch_ref=_reference_torch_ref,
        )  # fmt: skip

    @_TRN3_ONLY
    def test_ms_deformable_attention_sbuf_gather_nonfinite_edges(
        self, test_manager: Orchestrator, platform_target: Platforms
    ) -> None:
        """inf on every edge pixel of every level, samples up to half a level past the edges: the samples outside
        read only padding; the output is non-finite exactly where the reference is."""

        def plant(args):
            value = args["value"].astype(np.float32)
            for (H, W), start in zip(args["spatial_shapes"], args["level_start_index"], strict=True):
                level = value[:, start : start + H * W].reshape(value.shape[0], H, W, *value.shape[2:])
                level[:, 0], level[:, H - 1], level[:, :, 0], level[:, :, W - 1] = np.inf, -np.inf, np.inf, -np.inf
            args["value"] = value.astype(args["value"].dtype)

        self._run(
            test_manager, platform_target, 1, 263, 4, _SMALL, margin=0.5, alter=plant, comparator=_nonfinite_comparator
        )

    @_TRN3_ONLY
    def test_ms_deformable_attention_sbuf_gather_nonfinite_locations(
        self, test_manager: Orchestrator, platform_target: Platforms
    ) -> None:
        """NaN and infinite locations make only their own head's output NaN, as in the reference."""

        def plant(args):
            loc = args["sampling_locations"].astype(np.float32)
            rng = np.random.default_rng(5)
            hit = rng.random(loc.shape[:-1]) < 0.01  # (batch, query, head, level, point)
            specials = np.array([np.nan, np.inf, -np.inf], dtype=np.float32)[rng.integers(0, 3, size=loc.shape[:-1])]
            axis = rng.integers(0, 2, size=loc.shape[:-1])
            for a in range(2):
                coord = loc[..., a]
                coord[hit & (axis == a)] = specials[hit & (axis == a)]
            args["sampling_locations"] = loc.astype(args["sampling_locations"].dtype)

        self._run(
            test_manager, platform_target, 1, 300, 4, _SMALL, loc_dtype="float32", alter=plant,
            comparator=_nonfinite_comparator, torch_ref=_reference_torch_ref,
        )  # fmt: skip

    @_TRN3_ONLY
    @pytest.mark.parametrize(
        "n_heads, c_head, n_points, spatial_shapes, dtype, value_layout, sampling_locations_layout, align_corners, "
        "padding_mode, error_match",
        MSDA_SBUF_GATHER_REJECTED,
    )
    def test_ms_deformable_attention_sbuf_gather_rejects(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        n_heads,
        c_head,
        n_points,
        spatial_shapes,
        dtype,
        value_layout,
        sampling_locations_layout,
        align_corners,
        padding_mode,
        error_match,
    ) -> None:
        """Calls outside the kernel's scope are rejected while tracing, as sbuf_gather_supported says on the host."""
        assert not sbuf_gather_supported(
            n_heads,
            c_head,
            n_points,
            spatial_shapes,
            "float32" if dtype == nl.float32 else "bfloat16",
            "float32" if dtype == nl.float32 else "float16",
            "float32" if dtype == nl.float32 else "float16",
            value_layout,
            sampling_locations_layout,
            align_corners,
            padding_mode,
        )
        with pytest.raises(Exception, match=error_match):
            self._run(
                test_manager,
                platform_target,
                1,
                256,
                n_points,
                spatial_shapes,
                n_heads=n_heads,
                c_head=c_head,
                dtype=dtype,
                value_layout=value_layout,
                sampling_locations_layout=sampling_locations_layout,
                align_corners=align_corners,
                padding_mode=padding_mode,
            )

    @pytest.mark.platforms(
        exclude=[Platforms.TRN1, Platforms.TRN3, Platforms.TRN3_A0, Platforms.TRN3_PDS, Platforms.TRN3_PDS_A0]
    )
    @pytest.mark.fast
    def test_ms_deformable_attention_sbuf_gather_rejects_trn2(
        self, test_manager: Orchestrator, platform_target: Platforms
    ) -> None:
        """trn2 has no tensor indirection: the kernel rejects it while tracing."""
        with pytest.raises(Exception, match="supports trn3 only"):
            self._run(test_manager, platform_target, 1, 256, 4, _SMALL)
