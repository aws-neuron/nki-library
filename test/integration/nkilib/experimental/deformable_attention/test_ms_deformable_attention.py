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

"""Tests for Multi-Scale Deformable Attention kernel using UnitTestFramework."""

import nki.language as nl
import numpy as np
import pytest
from nkilib.experimental.deformable_attention.ms_deformable_attention import (
    ms_deformable_attention,
)
from nkilib.experimental.deformable_attention.ms_deformable_attention_quad_torch import (
    ms_deformable_attention_quad_torch_ref,
)
from nkilib.experimental.deformable_attention.ms_deformable_attention_torch import (
    ms_deformable_attention_torch_ref,
)

from test.integration.nkilib.utils.tensor_generators import gaussian_tensor_generator
from test.utils.common_dataclasses import CompilerArgs, LazyGoldenGenerator, Platforms, ValidationArgs
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper


def routed_torch_ref(
    value,
    spatial_shapes,
    level_start_index,
    sampling_locations,
    attention_weights,
    value_layout="BLNC",
    sampling_locations_layout="BQHLP2",
    align_corners=False,
    padding_mode="zeros",
    max_indices_per_indirect=None,
    gather_method="transpose",
):
    """The float64 reference with ms_deformable_attention's signature (the gather options do not change the result)."""
    return ms_deformable_attention_quad_torch_ref(
        value,
        spatial_shapes,
        level_start_index,
        sampling_locations,
        attention_weights,
        value_layout,
        sampling_locations_layout,
        align_corners,
        padding_mode,
    )


def generate_ms_deformable_attention_inputs(
    batch: int,
    n_queries: int,
    n_heads: int,
    c_head: int,
    n_levels: int,
    n_points: int,
    spatial_shapes: list,
    dtype,
    value_layout: str = "BLNC",
    sampling_locations_layout: str = "BQHLP2",
    align_corners: bool = False,
    padding_mode: str = "zeros",
    max_indices_per_indirect=None,
    gather_method: str = "transpose",
):
    """
    Generate inputs for multi-scale deformable attention kernel test.

    Args:
        batch: Batch size (B)
        n_queries: Number of queries (N_q)
        n_heads: Number of attention heads (N_h)
        c_head: Channels per head (C_h)
        n_levels: Number of feature pyramid levels (N_l)
        n_points: Number of sampling points per query per head per level (N_p)
        spatial_shapes: List of (H_i, W_i) tuples for each level
        dtype: Data type for tensors
        value_layout: "BLNC" or "BNLC"
        sampling_locations_layout: "BQHLP2" or "B2QHLP"
        align_corners: If True, [0,1] maps to [0, H-1]. If False, [0,1] maps to [-0.5, H-0.5]
        padding_mode: One of "zeros", "border", "reflection"

    Returns:
        dict: Dictionary of input tensors for kernel
    """
    np.random.seed(42)
    generate_tensor = gaussian_tensor_generator()

    # Compute total flattened length L and level start indices
    level_start_index_list = [0]
    for h, w in spatial_shapes:
        level_start_index_list.append(level_start_index_list[-1] + h * w)
    L = level_start_index_list[-1]
    level_start_index_list = level_start_index_list[:-1]

    # Generate value tensor based on layout
    if value_layout == "BLNC":
        value = generate_tensor(name="value", shape=(batch, L, n_heads, c_head), dtype=dtype)
    else:  # BNLC
        value = generate_tensor(name="value", shape=(batch, n_heads, L, c_head), dtype=dtype)

    spatial_shapes_tuple = tuple(tuple(shape) for shape in spatial_shapes)
    level_start_index_tuple = tuple(level_start_index_list)

    # Generate sampling_locations based on layout
    if sampling_locations_layout == "BQHLP2":
        sampling_locations = np.random.uniform(0.0, 1.0, size=(batch, n_queries, n_heads, n_levels, n_points, 2))
    else:  # B2QHLP
        sampling_locations = np.random.uniform(0.0, 1.0, size=(batch, 2, n_queries, n_heads, n_levels, n_points))
    sampling_locations = sampling_locations.astype(np.float32 if dtype == nl.float32 else np.float16)

    # Generate random attention_weights (B, N_q, N_h, N_l, N_p) that sum to 1 over (N_l, N_p)
    attention_weights = np.random.uniform(0.1, 1.0, size=(batch, n_queries, n_heads, n_levels, n_points))

    # Normalize to sum to 1 over (l, p) for each (b, q, h)
    attention_weights = attention_weights / attention_weights.sum(axis=(3, 4), keepdims=True)
    attention_weights = attention_weights.astype(np.float32 if dtype == nl.float32 else np.float16)

    return {
        "value": value,
        "spatial_shapes": spatial_shapes_tuple,
        "level_start_index": level_start_index_tuple,
        "sampling_locations": sampling_locations,
        "attention_weights": attention_weights,
        "value_layout": value_layout,
        "sampling_locations_layout": sampling_locations_layout,
        "align_corners": align_corners,
        "padding_mode": padding_mode,
        "max_indices_per_indirect": max_indices_per_indirect,
        "gather_method": gather_method,
    }


# fmt: off
MS_DEFORM_ATTN_PARAM_NAMES = (
    "batch, n_queries, n_heads, c_head, n_levels, n_points, spatial_shapes, dtype, value_layout, sampling_locations_layout, align_corners, padding_mode, max_indices_per_indirect, gather_method"
)

# Basic test parameters
MS_DEFORM_ATTN_BASIC_ALL_PARAMS = [
    # align_corners = False, padding_mode = zeros, BLNC layout
    (2, 256, 8, 32, 4, 8, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", None, "transpose"),
    (2, 256, 8, 32, 4, 8, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", None, "transpose"),
    # align_corners = False, padding_mode = border
    (1, 256, 8, 32, 4, 8, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16, "BLNC", "BQHLP2", False, "border", None, "transpose"),
    (1, 512, 8, 32, 4, 8, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16, "BLNC", "BQHLP2", False, "border", None, "transpose"),
    # align_corners = True, padding_mode = zeros
    (1, 256, 8, 32, 4, 8, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16, "BLNC", "BQHLP2", True, "zeros", None, "transpose"),
    (1, 256, 8, 32, 4, 8, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16, "BLNC", "BQHLP2", True, "zeros", None, "transpose"),
    # align_corners = True, padding_mode = border
    (1, 256, 8, 32, 4, 8, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16, "BLNC", "BQHLP2", True, "border", None, "transpose"),
    pytest.param(
        1, 256, 8, 32, 4, 8, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16,
        "BLNC", "BQHLP2", True, "border", None, "transpose", marks=pytest.mark.fast,
    ),
    # C_h > 128
    pytest.param(
        1, 256, 4, 256, 4, 4, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16,
        "BLNC", "BQHLP2", False, "zeros", None, "transpose", marks=[
            pytest.mark.fast,
            pytest.mark.keep_fast(reason="only fast row with C_h > 128: gather transposes compile over two C_h tiles"),
        ],
    ),
    # N_q % 128 != 0
    pytest.param(
        1, 263, 8, 32, 4, 8, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16,
        "BLNC", "BQHLP2", False, "zeros", None, "transpose",
    ),
    # BNLC values with B2QHLP locations: simulates on mainline's kernel but does not compile there for hardware
    (1, 256, 8, 32, 4, 8, [(50, 45), (25, 21), (13, 9), (5, 7)], nl.bfloat16, "BNLC", "B2QHLP", False, "zeros", None, "transpose"),
]

# Calls at the edges of ms_deformable_attention's kernel selection, run through the routed entry point against the float64
# reference: samples outside the levels, both location layouts, fp32, 1 and 2 points, few queries, an odd batch at LNC=2,
# single levels just under and over 576 px, and levels past the int16 seed-pair stride with 8 and 4 points.
_SMALL_LEVELS = [(50, 45), (25, 21), (13, 9), (5, 7)]
MS_DEFORM_ATTN_ROUTED_PARAM_NAMES = (
    "batch, n_queries, n_heads, c_head, n_points, spatial_shapes, dtype, sampling_locations_layout, margin, lnc"
)
MS_DEFORM_ATTN_ROUTED_PARAMS = [
    pytest.param(1, 256, 8, 32, 8, _SMALL_LEVELS, nl.bfloat16, "BQHLP2", 0.3, 1, marks=pytest.mark.fast, id="outside_levels"),
    pytest.param(1, 256, 8, 32, 8, _SMALL_LEVELS, nl.bfloat16, "B2QHLP", 0.1, 2, marks=pytest.mark.fast, id="b2qhlp_lnc2"),
    pytest.param(1, 256, 8, 32, 8, _SMALL_LEVELS, nl.float32, "BQHLP2", 0.1, 1, id="fp32"),
    pytest.param(2, 256, 8, 32, 2, _SMALL_LEVELS, nl.bfloat16, "BQHLP2", 0.1, 1, id="points_2"),
    pytest.param(1, 300, 8, 32, 1, [(50, 45)], nl.bfloat16, "BQHLP2", 0.1, 1, id="points_1"),
    pytest.param(1, 7, 8, 32, 8, _SMALL_LEVELS, nl.bfloat16, "BQHLP2", 0.1, 1, id="queries_7"),
    pytest.param(3, 256, 8, 32, 8, _SMALL_LEVELS, nl.bfloat16, "BQHLP2", 0.1, 2, id="odd_batch_lnc2"),
    pytest.param(1, 4000, 8, 32, 8, [(24, 24)], nl.bfloat16, "BQHLP2", 0.1, 1, id="local_576px"),
    pytest.param(1, 4000, 8, 32, 8, [(17, 34)], nl.bfloat16, "BQHLP2", 0.1, 1, id="sbuf_578px_quad"),
    pytest.param(1, 900, 8, 32, 8, [(200, 200)], nl.bfloat16, "BQHLP2", 0.1, 2, id="far_pairs_8pts_lnc2"),
    pytest.param(1, 900, 8, 32, 4, [(200, 200)], nl.bfloat16, "BQHLP2", 0.1, 2, id="far_pairs_4pts_lnc2"),
]


# The same rows without the fast mark, for the SBUF-gather kernel: it skips the B2QHLP rows and the rows the router
# already sends it, and its own fast rows compile it.
_SBUF_GATHER_ROUTED_PARAMS = [
    pytest.param(*p.values, id=p.id, marks=[m for m in p.marks if m.name != "fast"]) for p in MS_DEFORM_ATTN_ROUTED_PARAMS
]

def run_routed(test_manager, platform_target, kernel_entry, params, inference_args=None):
    """Run one MS_DEFORM_ATTN_ROUTED_PARAM_NAMES row through kernel_entry (ms_deformable_attention or an entry point
    with its signature) against the float64 reference."""
    from test.integration.nkilib.experimental.deformable_attention.test_ms_deformable_attention_quad import (
        _msda_comparator,
        generate_msda_inputs,
    )

    batch, n_queries, n_heads, c_head, n_points, spatial_shapes, dtype, sampling_locations_layout, margin, lnc = params
    inputs = {}

    def input_generator(test_config):
        value, shapes, starts, loc, aw = generate_msda_inputs(
            batch,
            n_queries,
            n_heads,
            c_head,
            len(spatial_shapes),
            n_points,
            spatial_shapes,
            dtype,
            "BLNC",
            sampling_locations_layout,
            margin,
            seed=batch * 131 + n_queries * 7 + n_points,
        )
        args = {
            "value": value,
            "spatial_shapes": shapes,
            "level_start_index": starts,
            "sampling_locations": loc,
            "attention_weights": aw,
            "value_layout": "BLNC",
            "sampling_locations_layout": sampling_locations_layout,
            "align_corners": False,
            "padding_mode": "zeros",
        }
        inputs.update(args, dtype=np.dtype(dtype))
        return args

    def output_tensors(kernel_input):
        return {"output": np.zeros((batch, n_queries, n_heads * c_head), dtype=dtype)}

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=kernel_entry,
        torch_ref=torch_ref_wrapper(routed_torch_ref),
        kernel_input_generator=input_generator,
        output_tensor_descriptor=output_tensors,
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
        custom_comparator=_msda_comparator(inputs),
        inference_args=inference_args,
    )

# The basic rows that trn2 and trn3 now route to quad (border padding, align_corners, N_q % 128 != 0, four 50 x 50
# levels), run on the indirect-DMA path itself: the kernel other targets, tuned gather options and sparse calls still
# use.
_BASIC_LEVELS = [(50, 45), (25, 21), (13, 9), (5, 7)]
# fmt: off
MS_DEFORM_ATTN_INDIRECT_PARAMS = [
    pytest.param(1, 512, 8, 32, 4, 8, _BASIC_LEVELS, nl.bfloat16, "BLNC", "BQHLP2", False, "border", None, "transpose", id="border"),
    pytest.param(1, 256, 8, 32, 4, 8, _BASIC_LEVELS, nl.bfloat16, "BLNC", "BQHLP2", True, "zeros", None, "transpose", id="align_corners"),
    pytest.param(1, 256, 8, 32, 4, 8, _BASIC_LEVELS, nl.bfloat16, "BLNC", "BQHLP2", True, "border", None, "transpose", id="align_corners_border"),
    pytest.param(1, 263, 8, 32, 4, 8, _BASIC_LEVELS, nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", None, "transpose", marks=pytest.mark.fast, id="nq_263"),
    pytest.param(1, 1250, 8, 32, 4, 8, [(50, 50)] * 4, nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", None, "transpose", id="sca_1250"),
]
# fmt: on

# BEVFormer test parameters
MS_DEFORM_ATTN_BEVFORMER_SLOW_PARAMS = [
    (1, 1024, 1, 512, 1, 1, [(57, 100)], nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", None, "transpose"),  # DCNv2
    (1, 2048, 1, 256, 1, 1, [(57, 100)], nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", None, "transpose"),  # DCNv2
    # BEVFormer Tiny (50x50)
    (
        1,
        1250,
        8,
        32,
        4,
        8,
        [(50, 50), (50, 50), (50, 50), (50, 50)],
        nl.bfloat16,
        "BLNC",
        "BQHLP2",
        False,
        "zeros",
        None,
        "transpose",
    ),  # SCA
    (1, 1250, 8, 32, 1, 4, [(50, 50)], nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", None, "transpose"),  # TSA
    (1, 450, 8, 32, 1, 4, [(50, 50)], nl.bfloat16, "BLNC", "BQHLP2", False, "zeros", None, "transpose"),  # Decoder
]
MS_DEFORM_ATTN_BEVFORMER_ALL_PARAMS = MS_DEFORM_ATTN_BEVFORMER_SLOW_PARAMS
# fmt: on


@pytest_test_metadata(name="MS Deformable Attention")
@pytest_marks(["deformable_attention", "ms_deform_attn"])
class TestMSDeformableAttention:
    @pytest_marks(["basic"])
    @pytest.mark.parametrize(MS_DEFORM_ATTN_PARAM_NAMES, MS_DEFORM_ATTN_BASIC_ALL_PARAMS)
    def test_ms_deformable_attention_basic(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch,
        n_queries,
        n_heads,
        c_head,
        n_levels,
        n_points,
        spatial_shapes,
        dtype,
        value_layout,
        sampling_locations_layout,
        align_corners,
        padding_mode,
        max_indices_per_indirect,
        gather_method,
    ):
        """Test multi-scale deformable attention basic configurations."""

        def input_generator(test_config):
            return generate_ms_deformable_attention_inputs(
                batch=batch,
                n_queries=n_queries,
                n_heads=n_heads,
                c_head=c_head,
                n_levels=n_levels,
                n_points=n_points,
                spatial_shapes=spatial_shapes,
                dtype=dtype,
                value_layout=value_layout,
                sampling_locations_layout=sampling_locations_layout,
                align_corners=align_corners,
                padding_mode=padding_mode,
                max_indices_per_indirect=max_indices_per_indirect,
                gather_method=gather_method,
            )

        def output_tensors(kernel_input):
            return {
                "out": np.zeros((batch, n_queries, n_heads * c_head), dtype=dtype),
            }

        def golden_generator():
            """Generate golden output using torch reference."""
            kernel_input = input_generator(None)
            return torch_ref_wrapper(ms_deformable_attention_torch_ref)(**kernel_input)

        # Create and run test framework
        test_framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=ms_deformable_attention,
            torch_ref=torch_ref_wrapper(ms_deformable_attention_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )

        custom_validation = ValidationArgs(
            golden_output=LazyGoldenGenerator(
                output_ndarray=output_tensors(None),
                lazy_golden_generator=golden_generator,
            ),
            relative_accuracy=0.01,
            absolute_accuracy=1e-06,
        )

        # Run test with custom validation
        test_framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            custom_validation_args=custom_validation,
        )

    @pytest_marks(["bevformer"])
    @pytest.mark.parametrize(MS_DEFORM_ATTN_PARAM_NAMES, MS_DEFORM_ATTN_BEVFORMER_ALL_PARAMS)
    def test_ms_deformable_attention_bevformer(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch,
        n_queries,
        n_heads,
        c_head,
        n_levels,
        n_points,
        spatial_shapes,
        dtype,
        value_layout,
        sampling_locations_layout,
        align_corners,
        padding_mode,
        max_indices_per_indirect,
        gather_method,
    ):
        """Test multi-scale deformable attention with BEVFormer configs."""

        def input_generator(test_config):
            return generate_ms_deformable_attention_inputs(
                batch=batch,
                n_queries=n_queries,
                n_heads=n_heads,
                c_head=c_head,
                n_levels=n_levels,
                n_points=n_points,
                spatial_shapes=spatial_shapes,
                dtype=dtype,
                value_layout=value_layout,
                sampling_locations_layout=sampling_locations_layout,
                align_corners=align_corners,
                padding_mode=padding_mode,
                max_indices_per_indirect=max_indices_per_indirect,
                gather_method=gather_method,
            )

        def output_tensors(kernel_input):
            return {
                "out": np.zeros((batch, n_queries, n_heads * c_head), dtype=dtype),
            }

        def golden_generator():
            """Generate golden output using torch reference."""
            kernel_input = input_generator(None)
            return torch_ref_wrapper(ms_deformable_attention_torch_ref)(**kernel_input)

        # Create test framework
        test_framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=ms_deformable_attention,
            torch_ref=torch_ref_wrapper(ms_deformable_attention_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )

        custom_validation = ValidationArgs(
            golden_output=LazyGoldenGenerator(
                output_ndarray=output_tensors(None),
                lazy_golden_generator=golden_generator,
            ),
            relative_accuracy=0.01,
            absolute_accuracy=1e-06,
        )

        # Run test with custom validation
        test_framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            custom_validation_args=custom_validation,
        )

    @pytest_marks(["routed"])
    @pytest.mark.platforms(exclude=[Platforms.TRN1])
    @pytest.mark.parametrize(MS_DEFORM_ATTN_ROUTED_PARAM_NAMES, MS_DEFORM_ATTN_ROUTED_PARAMS)
    def test_ms_deformable_attention_routed(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        batch,
        n_queries,
        n_heads,
        c_head,
        n_points,
        spatial_shapes,
        dtype,
        sampling_locations_layout,
        margin,
        lnc,
    ):
        """Calls at the edges of the kernel selection, through ms_deformable_attention, against the float64
        reference."""
        run_routed(
            test_manager,
            platform_target,
            ms_deformable_attention,
            (
                batch,
                n_queries,
                n_heads,
                c_head,
                n_points,
                spatial_shapes,
                dtype,
                sampling_locations_layout,
                margin,
                lnc,
            ),
        )

    @pytest_marks(["sbuf_gather"])
    @pytest.mark.platforms(exclude=[Platforms.TRN1, Platforms.TRN2])
    @pytest.mark.parametrize(MS_DEFORM_ATTN_ROUTED_PARAM_NAMES, _SBUF_GATHER_ROUTED_PARAMS)
    def test_ms_deformable_attention_sbuf_gather_routed(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        monkeypatch,
        batch,
        n_queries,
        n_heads,
        c_head,
        n_points,
        spatial_shapes,
        dtype,
        sampling_locations_layout,
        margin,
        lnc,
    ):
        """The routed edge-case calls the SBUF-gather kernel runs but the router sends elsewhere, forced to it through
        ms_deformable_attention."""
        from nkilib.experimental.deformable_attention import ms_deformable_attention as msda
        from nkilib.experimental.deformable_attention.ms_deformable_attention_sbuf_gather import (
            sbuf_gather_supported,
        )

        # The row's own dtypes, as run_routed generates them: float32 locations and weights for float32 values, else
        # float16.
        value_dtype = "float32" if dtype == nl.float32 else "bfloat16" if dtype == nl.bfloat16 else "float16"
        coords = "float32" if dtype == nl.float32 else "float16"
        supported = sbuf_gather_supported(
            n_heads, c_head, n_points, spatial_shapes, value_dtype, coords, coords, "BLNC", sampling_locations_layout
        )
        if not supported:
            pytest.skip("the SBUF-gather kernel does not run this call")
        call = msda._MsdaCall(
            B=batch, N_q=n_queries, N_h=n_heads, C_h=c_head, N_p=n_points,
            spatial_shapes=tuple(tuple(shape) for shape in spatial_shapes), value_layout="BLNC",
            sampling_locations_layout=sampling_locations_layout, align_corners=False, padding_mode="zeros",
            value_dtype=value_dtype, loc_dtype=coords, aw_dtype=coords, lnc=lnc, target="trn3",
        )  # fmt: skip
        if msda._builtin_backend(call) == "sbuf_gather":
            pytest.skip(
                "the router already sends this call to the SBUF-gather kernel (test_ms_deformable_attention_routed)"
            )
        forced = []

        def force_sbuf_gather(call, extra, builtin=None):
            forced.append(call)
            return "sbuf_gather"

        monkeypatch.setattr(msda, "_select_msda_backend", force_sbuf_gather)
        run_routed(
            test_manager,
            platform_target,
            ms_deformable_attention,
            (
                batch,
                n_queries,
                n_heads,
                c_head,
                n_points,
                spatial_shapes,
                dtype,
                sampling_locations_layout,
                margin,
                lnc,
            ),
        )
        assert forced, "ms_deformable_attention no longer asks _select_msda_backend: the kernel was not forced"

    @pytest_marks(["indirect"])
    @pytest.mark.platforms(exclude=[Platforms.TRN1])
    @pytest.mark.parametrize(MS_DEFORM_ATTN_PARAM_NAMES, MS_DEFORM_ATTN_INDIRECT_PARAMS)
    def test_ms_deformable_attention_indirect(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        monkeypatch,
        batch,
        n_queries,
        n_heads,
        c_head,
        n_levels,
        n_points,
        spatial_shapes,
        dtype,
        value_layout,
        sampling_locations_layout,
        align_corners,
        padding_mode,
        max_indices_per_indirect,
        gather_method,
    ):
        """The indirect kernel on trn2 and trn3, for the basic rows the kernel selection sends elsewhere."""
        from nkilib.experimental.deformable_attention import ms_deformable_attention as msda

        forced = []

        def force_indirect(call, extra, builtin=None):
            forced.append(call)
            return "indirect"

        monkeypatch.setattr(msda, "_select_msda_backend", force_indirect)
        self.test_ms_deformable_attention_basic(
            test_manager,
            platform_target,
            batch,
            n_queries,
            n_heads,
            c_head,
            n_levels,
            n_points,
            spatial_shapes,
            dtype,
            value_layout,
            sampling_locations_layout,
            align_corners,
            padding_mode,
            max_indices_per_indirect,
            gather_method,
        )
        assert forced, "ms_deformable_attention no longer asks _select_msda_backend: the indirect kernel was not forced"

    @pytest.mark.fast(cases=[{"platform_target": Platforms.TRN2}])
    def test_ms_deformable_attention_rejects_unknown_gather_method(self, test_manager: Orchestrator, platform_target):
        """gather_method is checked before the kernel selection, whichever kernel then runs the call."""
        with pytest.raises(Exception, match="gather_method must be"):
            self.test_ms_deformable_attention_basic(
                test_manager,
                platform_target,
                2,
                256,
                8,
                32,
                4,
                8,
                _BASIC_LEVELS,
                nl.bfloat16,
                "BLNC",
                "BQHLP2",
                False,
                "zeros",
                None,
                "bogus",
            )
