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
Multi-scale deformable attention kernel for NeuronCore.

Routes each call to the kernel measured fastest for it: ms_deformable_attention_quad, ms_deformable_attention_indirect
or, on trn3, ms_deformable_attention_sbuf_gather. Kernels installed separately can register with the router as extra backends (see
_register_backend); a call runs on one only through an entry point that allows it.
"""

from dataclasses import dataclass
from typing import Any, Callable, Optional

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import get_verified_program_sharding_info

# Re-exported: they lived here before the indirect kernel moved to its own file.
from .ms_deformable_attention_indirect import (  # noqa: F401
    FP32_EXACT_INT_MAX,
    INDEX_ALIGN,
    MSDeformAttnConfig,
    ms_deformable_attention_indirect,
)
from .ms_deformable_attention_quad import (
    _MSDA_QUAD_NKI_SUPPORTED,
    _TRN2_SBUF_BYTES,
    _plan_ms_deformable_attention_quad,
    ms_deformable_attention_quad,
)
from .ms_deformable_attention_sbuf_gather import _TRN3_SBUF_BYTES
from .ms_deformable_attention_sbuf_gather import ms_deformable_attention_sbuf_gather as _sbuf_gather_kernel
from .ms_deformable_attention_sbuf_gather import sbuf_gather_supported as _sbuf_gather_supported

# The targets quad and the extra backends run on, by NeuronCore. Routing is the same on both: the crossovers below were
# measured on trn2 and trn3, and every fit the router checks (quad's host-side plan, an extra backend's fit while tracing) uses
# trn2's SBUF (_TRN2_SBUF_BYTES) on trn3 too, so trn3's larger SBUF sends no call anywhere trn2 would not. The kernels
# then plan against the target's own SBUF while tracing; their plans only grow more permissive with more SBUF.
# Only trn3 has the tensor indirection ms_deformable_attention_sbuf_gather gathers with: it takes the trn3 calls it
# runs (see _builtin_backend), its fit planned against trn3's SBUF.
_TARGETS = {nisa.nc_version.gen3: "trn2", nisa.nc_version.gen4: "trn3"}

# The crossovers of _builtin_backend's rules, in samples of one head per level pixel or per query.
# Rule 1: at LNC=2, unless the programs split the batches, each program loads a whole single level (the SBUF-gather
# kernel) or builds its whole scratch (quad) for half the queries: with few samples per pixel, that load costs more
# than the indirect kernel's gathers.
_ONE_LEVEL_LNC2_MIN_SAMPLES_PER_PIXEL = 0.12
# Rule 4: the indirect kernel packs up to about a thousand queries in one tile, so a single level whose queries fit one
# tile costs it little per call: quad needs full gathers and more samples per pixel to win there. At LNC=2 without a
# batch split, each program still builds quad's whole scratch for half the queries; with fewer than
# _QUAD_DENSE_SAMPLES_PER_QUERY samples per query, the indirect kernel's half of the gathers is cheap enough that quad
# needs more samples per pixel again (set on trn2; on trn3 it reaches only calls the SBUF-gather kernel does not run).
_INDIRECT_ONE_TILE_QUERIES = 1024
_QUAD_MIN_SAMPLES_PER_PIXEL_ONE_TILE = 0.12
_QUAD_MIN_SAMPLES_PER_PIXEL_ONE_TILE_LNC2 = 0.2
_QUAD_DENSE_SAMPLES_PER_QUERY = 64
# Rule 5: quad pays per pixel to build its scratch and per sample to gather one row from it; the indirect kernel pays
# per sample, four gathers each, and per query tile. Quad wins once enough samples share a pixel and enough fill its
# gathers per query (on trn2 2-point calls already, at 16; on trn3 the indirect kernel kept those).
_QUAD_MIN_SAMPLES_PER_PIXEL = 0.1
_QUAD_FULL_SAMPLES_PER_QUERY = 32
_QUAD_MIN_SAMPLES_PER_QUERY = {"trn2": 16}
# Heads wider than this were not measured on quad; they stay on the indirect kernel unless they are float32, which only
# quad runs.
_QUAD_MAX_HEAD_CHANNELS = 64


@nki.jit
def ms_deformable_attention(
    value: nl.NkiTensor,
    spatial_shapes: tuple,
    level_start_index: tuple,
    sampling_locations: nl.NkiTensor,
    attention_weights: nl.NkiTensor,
    value_layout: str = "BLNC",
    sampling_locations_layout: str = "BQHLP2",
    align_corners: bool = False,
    padding_mode: str = "zeros",
    max_indices_per_indirect: Optional[int] = None,
    gather_method: str = "transpose",
) -> nl.NkiTensor:
    """
    Multi-scale deformable attention, run on the kernel measured fastest for the call.

    Dimensions:
        B: Batch size
        N_q: Number of queries
        N_h: Number of attention heads
        C_h: Channels per head
        N_l: Number of feature pyramid levels
        N_p: Number of sampling points per query per head per level
        L: Total flattened spatial dimension (sum of H_i * W_i across all levels)
        H_i: Height of feature map at level i
        W_i: Width of feature map at level i

    Args:
        value (nl.NkiTensor): Value tensor in HBM. Shape depends on value_layout:
            - If value_layout="BLNC": (B, L, N_h, C_h)
            - If value_layout="BNLC": (B, N_h, L, C_h)
        spatial_shapes (tuple): Tuple of (H_i, W_i) tuples specifying spatial dimensions for each level
        level_start_index (tuple): Tuple of start indices for each level in the flattened L dimension
        sampling_locations (nl.NkiTensor): Normalized sampling coordinates in HBM. Shape depends on layout:
            - If sampling_locations_layout="BQHLP2": (B, N_q, N_h, N_l, N_p, 2)
            - If sampling_locations_layout="B2QHLP": (B, 2, N_q, N_h, N_l, N_p)
        attention_weights (nl.NkiTensor): Attention weights in HBM, shape (B, N_q, N_h, N_l, N_p)
        value_layout (str): Layout of value tensor, either "BLNC" or "BNLC". Default: "BLNC"
        sampling_locations_layout (str): Layout of sampling_locations, either "BQHLP2" or "B2QHLP". Default: "BQHLP2"
        align_corners (bool): If True, coordinates map [0,1] to [0, H-1]. If False, map to [-0.5, H-0.5]. Default: False
        padding_mode (str): Padding mode for out-of-bounds coordinates, either "zeros" or "border". Default: "zeros"
        max_indices_per_indirect (Optional[int]): Cap on gather indices (P_MAX * M_batch) per batched
            gather. Setting this enables the batched indirect gather path (M_batch =
            cap // P_MAX); None disables it (each (head, level) gathered separately). Default: None
        gather_method (str): How values are gathered: "transpose" (dma_transpose to [channel, query]
            then nc_transpose to [query, channel]) or "copy" (indirect dma_copy to [query, channel]).
            Default: "transpose"

    Returns:
        output (nl.NkiTensor): Attention output in HBM, shape (B, N_q, N_h * C_h)

    Notes:
        On trn3 the calls ms_deformable_attention_sbuf_gather runs (8 heads x 32 bfloat16 channels, 1, 2, 4 or 8 points,
        BLNC and BQHLP2, zeros padding, align_corners=False, levels that fit SBUF) run on it, but for a single level at
        LNC=2 at very few samples per pixel. The others, and every call on trn2, run on the kernel measured fastest for
        it (see _select_msda_backend):
        ms_deformable_attention_quad from a few samples per pixel, for float32 values and where its gathers are full,
        and ms_deformable_attention_indirect otherwise (few samples per query or per pixel, a single level whose
        queries fit one of its query tiles, other targets, and whenever max_indices_per_indirect or gather_method is
        set, as they apply to that kernel only).

    Pseudocode:
        # For each batch, query, and head:
        for b in range(B):
            for q in range(N_q):
                for h in range(N_h):
                    output[b, q, h*C_h:(h+1)*C_h] = 0
                    # For each level and sampling point:
                    for l in range(N_l):
                        for p in range(N_p):
                            # Get normalized coordinates and scale to pixel space
                            x, y = sampling_locations[b, q, h, l, p]
                            x_scaled = x * (H_l - 1) if align_corners else x * H_l - 0.5
                            y_scaled = y * (W_l - 1) if align_corners else y * W_l - 0.5

                            # Compute bilinear interpolation corners
                            x0, y0 = floor(x_scaled), floor(y_scaled)
                            x1, y1 = x0 + 1, y0 + 1

                            # Clamp to valid range
                            x0_c, y0_c = clamp(x0, 0, H_l-1), clamp(y0, 0, W_l-1)
                            x1_c, y1_c = clamp(x1, 0, H_l-1), clamp(y1, 0, W_l-1)

                            # Compute bilinear weights
                            dx, dy = x_scaled - x0, y_scaled - y0
                            w_00 = (1 - dx) * (1 - dy)
                            w_01 = (1 - dx) * dy
                            w_10 = dx * (1 - dy)
                            w_11 = dx * dy

                            # Apply padding mode (zeros: mask OOB, border: use clamped)
                            if padding_mode == "zeros":
                                # Zero out weights for out-of-bounds corners
                                w_00 *= (x0 == x0_c) * (y0 == y0_c)
                                w_01 *= (x0 == x0_c) * (y1 == y1_c)
                                w_10 *= (x1 == x1_c) * (y0 == y0_c)
                                w_11 *= (x1 == x1_c) * (y1 == y1_c)

                            # Gather values and accumulate weighted sum
                            attn_w = attention_weights[b, q, h, l, p]
                            output[b, q, h*C_h:(h+1)*C_h] += (
                                w_00 * attn_w * value[b, level_start_index[l] + x0_c*W_l + y0_c, h, :] +
                                w_01 * attn_w * value[b, level_start_index[l] + x0_c*W_l + y1_c, h, :] +
                                w_10 * attn_w * value[b, level_start_index[l] + x1_c*W_l + y0_c, h, :] +
                                w_11 * attn_w * value[b, level_start_index[l] + x1_c*W_l + y1_c, h, :]
                            )
    """
    return _route(
        value,
        spatial_shapes,
        level_start_index,
        sampling_locations,
        attention_weights,
        value_layout,
        sampling_locations_layout,
        align_corners,
        padding_mode,
        max_indices_per_indirect,
        gather_method,
        allowed=(),
    )


@dataclass(frozen=True)
class _Backend:
    """A kernel that registers with the router (see _register_backend). While tracing, a call allowed to run on it does
    when prefers(call, builtin) holds and fits(...) accepts it against trn2's SBUF."""

    name: str
    # Host-side: whether the backend runs the call and was measured faster on it than builtin, the kernel the router
    # picks without extra backends ("quad", "indirect" or "sbuf_gather"), from the call's shapes and target.
    prefers: Callable[["_MsdaCall", str], bool]
    # While tracing: fits(value, spatial_shapes, level_start_index, sampling_locations, attention_weights,
    # value_layout=, sampling_locations_layout=, align_corners=, padding_mode=, lnc=, sbuf_bytes=) -> bool
    fits: Callable[..., bool]
    # The kernel, called with the same tensors and routing arguments (without lnc and sbuf_bytes).
    kernel: Callable[..., Any]


_BACKENDS: dict = {}


def _register_backend(backend: _Backend) -> None:
    """Register an extra backend under backend.name, replacing one registered before under that name."""
    _BACKENDS[backend.name] = backend


def _route(
    value,
    spatial_shapes,
    level_start_index,
    sampling_locations,
    attention_weights,
    value_layout,
    sampling_locations_layout,
    align_corners,
    padding_mode,
    max_indices_per_indirect,
    gather_method,
    allowed: tuple,
):
    """The body of ms_deformable_attention, traced inside the calling kernel: route the call and run its kernel.
    allowed names the registered extra backends the call may run on (see _register_backend); () allows none."""
    # LNC sharding on Q dimension
    _, lnc, _ = get_verified_program_sharding_info("ms_deformable_attention", (0, 1))

    kernel_assert(
        gather_method in ("transpose", "copy"),
        f"gather_method must be 'transpose' or 'copy', got {gather_method=}",
    )
    target = _TARGETS.get(nisa.get_nc_version(), "other")
    N_q, N_h, _, N_p = attention_weights.shape[1:]
    call = _MsdaCall(
        B=value.shape[0],
        N_q=N_q,
        N_h=N_h,
        C_h=value.shape[3],
        N_p=N_p,
        spatial_shapes=tuple(tuple(shape) for shape in spatial_shapes),
        value_layout=value_layout,
        sampling_locations_layout=sampling_locations_layout,
        align_corners=align_corners,
        padding_mode=padding_mode,
        value_dtype=str(value.dtype),
        loc_dtype=str(sampling_locations.dtype),
        aw_dtype=str(attention_weights.dtype),
        lnc=lnc,
        target=target,
        indirect_options=max_indices_per_indirect is not None or gather_method != "transpose",
    )
    routed_args = dict(
        value_layout=value_layout,
        sampling_locations_layout=sampling_locations_layout,
        align_corners=align_corners,
        padding_mode=padding_mode,
    )
    tensors = (value, spatial_shapes, level_start_index, sampling_locations, attention_weights)
    backend = _pick(call, allowed, tensors, routed_args)
    if backend in ("quad", "indirect", "sbuf_gather"):
        if backend == "quad":
            return ms_deformable_attention_quad(*tensors, **routed_args)
        if backend == "sbuf_gather":
            return _sbuf_gather_kernel(*tensors, **routed_args)
        return ms_deformable_attention_indirect(
            *tensors, **routed_args, max_indices_per_indirect=max_indices_per_indirect, gather_method=gather_method
        )
    kernel_assert(
        backend in allowed and backend in _BACKENDS,
        f"ms_deformable_attention: backend {backend!r} was selected but is not allowed or not registered",
    )
    return _BACKENDS[backend].kernel(*tensors, **routed_args)


def _pick(call: "_MsdaCall", allowed: tuple, tensors: tuple, routed_args: dict) -> str:
    """The kernel _route runs: the router's own pick, computed once, unless an allowed extra backend prefers and fits
    the call (see _select_msda_backend). Extra backends are not asked about calls with indirect options."""
    builtin = None if call.indirect_options else _builtin_backend(call)
    extra = None if builtin is None else _extra_backend(call, builtin, allowed, tensors, routed_args)
    return _select_msda_backend(call, extra, builtin)


def _extra_backend(call: "_MsdaCall", builtin: str, allowed: tuple, tensors: tuple, routed_args: dict) -> Optional[str]:
    """The first allowed, registered extra backend that prefers this call over the router's own pick (builtin, from
    _builtin_backend) and fits it against trn2's SBUF, else None. The fit (made while tracing) is asked only of backends
    the preference chose. _pick does not ask about calls with indirect options."""
    if call.target not in _TARGETS.values() or not allowed:
        return None
    for name in allowed:
        backend = _BACKENDS.get(name)
        if backend is not None and backend.prefers(call, builtin):
            if backend.fits(*tensors, **routed_args, lnc=call.lnc, sbuf_bytes=_TRN2_SBUF_BYTES):
                return name
    return None


@dataclass(frozen=True)
class _MsdaCall:
    """The parts of an ms_deformable_attention call that pick its kernel (see _select_msda_backend)."""

    B: int
    N_q: int
    N_h: int
    C_h: int
    N_p: int
    spatial_shapes: tuple
    value_layout: str
    sampling_locations_layout: str
    align_corners: bool
    padding_mode: str
    value_dtype: str  # "bfloat16", "float16" or "float32"
    loc_dtype: str
    aw_dtype: str
    lnc: int
    target: str  # "trn2", "trn3" or "other" (see _TARGETS)
    indirect_options: bool = (
        False  # the caller set the indirect kernel's gather options (max_indices_per_indirect, gather_method)
    )

    @property
    def pixels(self) -> int:
        return sum(h * w for h, w in self.spatial_shapes)

    @property
    def samples_per_pixel(self) -> float:
        """Samples of one head per level pixel: the work per element of the quad scratch."""
        return self.N_q * self.N_p * len(self.spatial_shapes) / self.pixels


def _quad_supports(call: _MsdaCall) -> bool:
    """Whether ms_deformable_attention_quad accepts this call: the checks it makes while tracing (trn2 or trn3,
    nki 0.7.0, layouts, padding, dtypes), its SBUF plan with trn2's SBUF (see _TARGETS), and a quad scratch below
    2^24 rows."""
    if (
        call.target not in _TARGETS.values()
        or not _MSDA_QUAD_NKI_SUPPORTED
        or call.padding_mode not in ("zeros", "border")
    ):
        return False
    if any(dt not in ("bfloat16", "float16", "float32") for dt in (call.value_dtype, call.loc_dtype, call.aw_dtype)):
        return False
    nbytes = {"bfloat16": 2, "float16": 2, "float32": 4}
    plan = _plan_ms_deformable_attention_quad(
        call.N_h,
        call.C_h,
        len(call.spatial_shapes),
        call.N_p,
        nbytes[call.value_dtype],
        nbytes[call.loc_dtype],
        nbytes[call.aw_dtype],
        _TRN2_SBUF_BYTES,
    )
    scratch_rows = call.B * call.N_h * sum((h + 2) * (w + 2) for h, w in call.spatial_shapes)
    return plan.ok and scratch_rows < FP32_EXACT_INT_MAX


def _sbuf_gather_supports(call: _MsdaCall) -> bool:
    """Whether ms_deformable_attention_sbuf_gather accepts this call: trn3, and the checks and SBUF plan it makes while
    tracing (sbuf_gather_supported, with trn3's SBUF)."""
    return call.target == "trn3" and _sbuf_gather_supported(
        call.N_h,
        call.C_h,
        call.N_p,
        call.spatial_shapes,
        call.value_dtype,
        call.loc_dtype,
        call.aw_dtype,
        call.value_layout,
        call.sampling_locations_layout,
        call.align_corners,
        call.padding_mode,
        _TRN3_SBUF_BYTES,
    )


def _select_msda_backend(call: _MsdaCall, extra: Optional[str], builtin: Optional[str] = None) -> str:
    """The kernel that runs this call: the indirect kernel when the caller tuned its gather (max_indices_per_indirect,
    gather_method), then an allowed extra backend that prefers and fits the call (see _extra_backend), else
    _builtin_backend's pick (builtin, when the caller already has it)."""
    if call.indirect_options:
        return "indirect"
    if extra is not None:
        return extra
    return builtin if builtin is not None else _builtin_backend(call)


def _builtin_backend(call: _MsdaCall) -> str:
    """The kernel ms_deformable_attention picks without extra backends, for a call without indirect options (those go to
    the indirect kernel first, see _select_msda_backend), by five rules in order:

    1. One level at LNC=2 without a batch split, below _ONE_LEVEL_LNC2_MIN_SAMPLES_PER_PIXEL (not float32): indirect.
    2. On trn3, a call ms_deformable_attention_sbuf_gather runs: sbuf_gather.
    3. A call quad does not run: indirect; float32 values: quad (the indirect kernel's default gather, a DMA transpose
       of 2-byte elements, does not run them); heads wider than _QUAD_MAX_HEAD_CHANNELS channels: indirect.
    4. One level whose queries fit one indirect query tile: quad from _QUAD_FULL_SAMPLES_PER_QUERY samples per query
       and _QUAD_MIN_SAMPLES_PER_PIXEL_ONE_TILE per pixel (_QUAD_MIN_SAMPLES_PER_PIXEL_ONE_TILE_LNC2 at LNC=2 without a
       batch split, below _QUAD_DENSE_SAMPLES_PER_QUERY samples per query), else indirect.
    5. Otherwise quad from _QUAD_MIN_SAMPLES_PER_QUERY samples per query and _QUAD_MIN_SAMPLES_PER_PIXEL per pixel;
       else indirect.
    """
    one_level = len(call.spatial_shapes) == 1
    batch_split = call.lnc > 1 and call.B % call.lnc == 0
    if (
        one_level
        and call.lnc > 1
        and not batch_split
        and call.value_dtype != "float32"
        and call.samples_per_pixel < _ONE_LEVEL_LNC2_MIN_SAMPLES_PER_PIXEL
    ):
        return "indirect"
    if _sbuf_gather_supports(call):
        return "sbuf_gather"
    if not _quad_supports(call):
        return "indirect"
    if call.value_dtype == "float32":
        return "quad"
    samples_per_query = call.N_h * call.N_p
    if call.C_h > _QUAD_MAX_HEAD_CHANNELS:
        return "indirect"
    if one_level and call.N_q <= _INDIRECT_ONE_TILE_QUERIES:
        min_samples_per_pixel = (
            _QUAD_MIN_SAMPLES_PER_PIXEL_ONE_TILE_LNC2
            if call.lnc > 1 and not batch_split and samples_per_query < _QUAD_DENSE_SAMPLES_PER_QUERY
            else _QUAD_MIN_SAMPLES_PER_PIXEL_ONE_TILE
        )
        quad = samples_per_query >= _QUAD_FULL_SAMPLES_PER_QUERY and call.samples_per_pixel >= min_samples_per_pixel
        return "quad" if quad else "indirect"
    min_samples_per_query = _QUAD_MIN_SAMPLES_PER_QUERY.get(call.target, _QUAD_FULL_SAMPLES_PER_QUERY)
    quad = samples_per_query >= min_samples_per_query and call.samples_per_pixel >= _QUAD_MIN_SAMPLES_PER_PIXEL
    return "quad" if quad else "indirect"
