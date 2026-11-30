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

"""Resolve matmul_mxfp8 tilings from caller-owned tuned configs, on the host.

A framework that keeps its own tuned configs (a JSON file of ``{key: entry}`` in the
``_AUTOTUNE_CACHE`` format) asks these helpers for the tiling of a call before it makes
the call, then passes the result to the kernel::

    tiling = resolve_matmul_mxfp8_configs(lhs, rhs, overlays=[path], **kw)
    matmul_mxfp8(lhs, rhs, **kw, **tiling)

The helpers take the arguments the kernel takes, build the operand descriptors, LNC2
mode and cache key with the same code the kernel runs, and look the key up in the
overlays. A hit returns the tiling as explicit kernel arguments, which the kernel treats
as "do not autotune"; a miss returns nothing, so the kernel falls back to
``_AUTOTUNE_CACHE`` and its heuristic as usual. The caller never handles keys, operand
layout rules or entry fields.

Operands only need ``.shape`` (and ``.dtype`` for x4 detection): framework tensors,
including fake ones, or plain shape tuples.
"""

import json
import os
from typing import Any, Dict, Iterable, Optional, Sequence

from ..mxfp_utils.mxfp8_utils.common_dataclasses import TensorOrientation
from ._matmul_mxfp8_constants import operand_precision
from .matmul_mxfp8_config import MatmulMxfp8KernelConfig
from .matmul_mxfp8_constants import autotune_cache_key
from .matmul_mxfp8_generic_kernel import (
    _build_operand_descriptors,
    _descriptor_cache_key_flags,
    _resolve_operand_lnc2,
)

# Entry fields matmul_mxfp8 takes as arguments. TILES_IN_LOAD_K is cached by the sweep
# but is not a matmul_mxfp8 argument, so an entry that sets it cannot be passed down.
_REQUIRED_FIELDS = ("TILES_IN_BLOCK_M", "TILES_IN_BLOCK_N", "TILES_IN_BLOCK_K", "TILES_IN_LOAD_M", "TILES_IN_LOAD_N")
_UNPASSABLE_FIELDS = ("TILES_IN_LOAD_K",)
# auto_generate_default's defaults when it serves a cache entry without these fields.
_DEFAULT_TILE = {"tile_m": 128, "tile_k": 512, "tile_n": 512}

_overlay_cache: Dict[str, Dict[str, Any]] = {}
_logged_keys = set()

# MXFP8_NKI_TUNED_CONFIGS_DUMP=<path>: append one JSON line per resolver call with the call's
# operand shapes/dtypes, its other arguments and the resolved keys, so a tuner can replay the
# exact calls a framework makes (written by rank 0 only).
_DUMP_ENV = "MXFP8_NKI_TUNED_CONFIGS_DUMP"


def _dump_value(value):
    if hasattr(value, "shape"):
        return {"shape": [int(d) for d in value.shape], "dtype": str(getattr(value, "dtype", None))}
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_dump_value(v) for v in value]
    return str(value)


def _dump_call(kernel, operands, kernel_kwargs, keys, hits):
    path = os.environ.get(_DUMP_ENV)
    if not path or os.environ.get("RANK", "0") != "0":
        return
    record = {
        "kernel": kernel,
        "operands": {name: _dump_value(value) for name, value in operands.items() if value is not None},
        "kwargs": {name: _dump_value(value) for name, value in kernel_kwargs.items()},
        "keys": keys,
        "hits": hits,
    }
    with open(path, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


class _HostOperand:
    """Shape/dtype stand-in, so TensorDescriptor can run outside a kernel."""

    def __init__(self, operand):
        if hasattr(operand, "shape"):
            self.shape = tuple(int(d) for d in operand.shape)
            self.dtype = getattr(operand, "dtype", "")
        else:
            self.shape = tuple(int(d) for d in operand)
            self.dtype = ""


def _host(operand):
    return None if operand is None else _HostOperand(operand)


def _load_overlays(overlays: Iterable) -> Sequence[Dict[str, Any]]:
    tables = []
    for overlay in overlays:
        if isinstance(overlay, dict):
            tables.append(overlay)
            continue
        path = os.fspath(overlay)
        if path not in _overlay_cache:
            with open(path) as f:
                _overlay_cache[path] = json.load(f)
        tables.append(_overlay_cache[path])
    return tables


def _lookup(key, overlays) -> Optional[Dict[str, Any]]:
    # Later overlays win.
    for table in reversed(_load_overlays(overlays)):
        entry = table.get(key)
        if entry is not None:
            if any(f in entry for f in _UNPASSABLE_FIELDS) or any(f not in entry for f in _REQUIRED_FIELDS):
                return None
            return entry
    return None


def _resolve_call(
    lhs,
    rhs,
    overlays,
    log_lookups,
    lhs_scales=None,
    rhs_scales=None,
    lhs_is_swizzled=True,
    rhs_is_swizzled=True,
    load_with_PE_swizzle=False,
    lhs_orientation=None,
    rhs_orientation=None,
    fast_dma_transpose=False,
    quant_scheme="wrapX",
    disable_dma_transpose=False,
    run_with_lnc2=True,
    lnc_2_shard_rhs=None,
    **_unused,
):
    """(config with M/K/N/LNC2/scheme set, key, overlay entry or None) for one call."""
    lhs_td, rhs_td, resolved_quant_scheme = _build_operand_descriptors(
        _host(lhs),
        _host(rhs),
        _host(lhs_scales),
        _host(rhs_scales),
        lhs_is_swizzled,
        rhs_is_swizzled,
        load_with_PE_swizzle,
        lhs_orientation,
        rhs_orientation,
        fast_dma_transpose,
        quant_scheme,
        disable_dma_transpose,
    )
    K, M = lhs_td.logical_shape
    _, N = rhs_td.logical_shape
    config = MatmulMxfp8KernelConfig(
        M=M,
        K=K,
        N=N,
        lnc_sharding=_resolve_operand_lnc2(lhs_td, rhs_td, run_with_lnc2, lnc_2_shard_rhs),
        quant_scheme=resolved_quant_scheme,
    )
    flags = _descriptor_cache_key_flags(lhs_td, rhs_td)
    # The key auto_generate_default looks up: fast_dma_transpose only applies to an
    # unswizzled operand.
    key = autotune_cache_key(
        M,
        K,
        N,
        operand_precision(lhs_td.is_quantized, lhs_td.is_x4),
        operand_precision(rhs_td.is_quantized, rhs_td.is_x4),
        flags["lhs_is_swizzled"],
        flags["rhs_is_swizzled"],
        flags["lhs_load_with_PE_swizzle"],
        flags["rhs_load_with_PE_swizzle"],
        config.quant_scheme,
        config.run_with_lnc2,
        config.lnc_2_shard_rhs,
        lhs_fast_dma_transpose=fast_dma_transpose and not flags["lhs_is_swizzled"],
        rhs_fast_dma_transpose=fast_dma_transpose and not flags["rhs_is_swizzled"],
        disable_dma_transpose=disable_dma_transpose,
        lhs_k_by_f=flags["lhs_k_by_f"],
        rhs_k_by_f=flags["rhs_k_by_f"],
    )
    entry = _lookup(key, overlays) if overlays else None
    if log_lookups and key not in _logged_keys:
        _logged_keys.add(key)
        print(f"MXFP8_AUTOTUNE shape={M}x{K}x{N} key={key} hit={entry is not None}", flush=True)
    return config, key, entry


def _tiling_kwargs(entry) -> Dict[str, Any]:
    tile = {name: entry.get(name, default) for name, default in _DEFAULT_TILE.items()}
    return dict(
        TILES_IN_BLOCK_M=entry["TILES_IN_BLOCK_M"],
        TILES_IN_BLOCK_N=entry["TILES_IN_BLOCK_N"],
        TILES_IN_BLOCK_K=entry["TILES_IN_BLOCK_K"],
        TILES_IN_LOAD_M=entry["TILES_IN_LOAD_M"],
        TILES_IN_LOAD_N=entry["TILES_IN_LOAD_N"],
        lhs_matmul_tile_shape_logical=(tile["tile_k"], tile["tile_m"]),
        rhs_matmul_tile_shape_logical=(tile["tile_k"], tile["tile_n"]),
        spill_reload=bool(entry.get("spill_reload", False)),
        psum_copy_in_ratio=entry.get("psum_copy_in_ratio"),
        strided_copy_swizzle_1x32_ratio=entry.get("strided_copy_swizzle_1x32_ratio"),
    )


def resolve_matmul_mxfp8_configs(lhs, rhs, overlays=(), log_lookups: bool = False, **kernel_kwargs) -> Dict[str, Any]:
    """matmul_mxfp8 tiling arguments for this call from ``overlays``, or ``{}``.

    Args:
        lhs, rhs: The call's operands (or their shapes), exactly as passed to matmul_mxfp8.
        overlays: Tuned-config JSON paths or ``{key: entry}`` dicts; later ones win.
        log_lookups: Print each distinct lookup once as
            ``MXFP8_AUTOTUNE shape=MxKxN key=... hit=...`` (MxKxN = full, pre-LNC2 dims).
        **kernel_kwargs: The rest of the matmul_mxfp8 arguments for the call. Layout ones
            (``*_scales``, ``*_is_swizzled``, ``load_with_PE_swizzle``, ``*_orientation``,
            ``fast_dma_transpose``, ``quant_scheme``, ``disable_dma_transpose``,
            ``run_with_lnc2``, ``lnc_2_shard_rhs``) select the key; others are ignored.

    Returns:
        TILES_IN_*, tile shapes, spill_reload and the ratio knobs for a hit; ``{}`` for a
        miss, leaving the call to the kernel's own cache and heuristic.
    """
    _, key, entry = _resolve_call(lhs, rhs, overlays, log_lookups, **kernel_kwargs)
    _dump_call("matmul_mxfp8", {"lhs": lhs, "rhs": rhs}, kernel_kwargs, [key], [entry is not None])
    return {} if entry is None else _tiling_kwargs(entry)


def _backward_phase_operands(
    output_grad,
    weights,
    input_activation,
    output_grad_scales=None,
    weight_scales=None,
    input_scales=None,
    output_grad_is_swizzled=False,
    weights_is_swizzled=False,
    input_is_swizzled=False,
    weights_is_f_by_k=False,
    input_is_f_by_k=False,
    disable_dma_transpose=False,
):
    """The operand / layout arguments matmul_mxfp8_backward passes to each phase's
    matmul_mxfp8 call, as (dX, dW). Mirrors that kernel's phase calls, so a resolved phase
    config is looked up under the key the phase itself builds (test_matmul_mxfp8_tuning
    checks the built-in cache entries resolve through it)."""
    input_grad_operands = dict(
        lhs=output_grad,
        rhs=weights,
        lhs_scales=output_grad_scales,
        rhs_scales=weight_scales,
        # dY is [M, N] and phase 1 contracts over N, so it is F-by-K (None auto-resolves).
        lhs_orientation=None,
        # W is [N, K] contracted over N, so it is K-by-F. Derive from is_swizzled: an
        # unswizzled operand must declare K_BY_F so TensorDescriptor sets load_with_PE_swizzle;
        # a swizzled operand is already K-by-F but matmul_mxfp8 rejects an explicit K_BY_F on a
        # pre-swizzled input, so it must pass None (auto-resolves to K_BY_F).
        # W is F-by-K when passed pre-transposed ([K, N]): skips the loader's K-by-F
        # round-trip transpose so only dY transposes. Else K-by-F ([N, K], the default).
        rhs_orientation=(
            TensorOrientation.F_BY_K
            if weights_is_f_by_k
            else (None if weights_is_swizzled else TensorOrientation.K_BY_F)
        ),
        lhs_is_swizzled=output_grad_is_swizzled,
        rhs_is_swizzled=weights_is_swizzled,
        # When W is F-by-K neither dX operand is K-by-F, so the flag is a load-path no-op:
        # gate it off so dX keys as the DMA entry (its no-DMA cache key would never be hit).
        disable_dma_transpose=disable_dma_transpose and not weights_is_f_by_k,
    )
    weight_grad_operands = dict(
        lhs=output_grad,
        rhs=input_activation,
        lhs_scales=output_grad_scales,
        rhs_scales=input_scales,
        # Both operands contract over M here, so both are K-by-F. Derive from is_swizzled
        # (see phase 1): K_BY_F declares the layout for an unswizzled operand, None
        # (auto-resolves to K_BY_F) satisfies matmul_mxfp8's assert for a swizzled one.
        lhs_orientation=None if output_grad_is_swizzled else TensorOrientation.K_BY_F,
        # X is F-by-K when passed pre-transposed ([K, M]): avoids its transpose so dY
        # (K-by-F lhs) is the sole transpose in dW. Else K-by-F ([M, K], the default).
        rhs_orientation=(
            TensorOrientation.F_BY_K if input_is_f_by_k else (None if input_is_swizzled else TensorOrientation.K_BY_F)
        ),
        lhs_is_swizzled=output_grad_is_swizzled,
        rhs_is_swizzled=input_is_swizzled,
        disable_dma_transpose=disable_dma_transpose,
    )
    return input_grad_operands, weight_grad_operands


def resolve_matmul_mxfp8_backward_configs(
    output_grad,
    weights,
    input_activation,
    overlays=(),
    log_lookups: bool = False,
    output_grad_scales=None,
    weight_scales=None,
    input_scales=None,
    output_grad_is_swizzled=False,
    weights_is_swizzled=False,
    input_is_swizzled=False,
    weights_is_f_by_k=False,
    input_is_f_by_k=False,
    disable_dma_transpose=False,
    **kernel_kwargs,
) -> Dict[str, Optional[MatmulMxfp8KernelConfig]]:
    """matmul_mxfp8_backward ``input_grad_config`` / ``weight_grad_config`` from ``overlays``.

    Takes the arguments matmul_mxfp8_backward takes and resolves each phase's
    matmul_mxfp8 call as resolve_matmul_mxfp8_configs does. A phase without an entry gets
    None, so the kernel tiles it itself.
    """
    phase_operands = _backward_phase_operands(
        output_grad,
        weights,
        input_activation,
        output_grad_scales=output_grad_scales,
        weight_scales=weight_scales,
        input_scales=input_scales,
        output_grad_is_swizzled=output_grad_is_swizzled,
        weights_is_swizzled=weights_is_swizzled,
        input_is_swizzled=input_is_swizzled,
        weights_is_f_by_k=weights_is_f_by_k,
        input_is_f_by_k=input_is_f_by_k,
        disable_dma_transpose=disable_dma_transpose,
    )
    configs, keys, hits = [], [], []
    for operands in phase_operands:
        operands = dict(operands)
        lhs, rhs = operands.pop("lhs"), operands.pop("rhs")
        config, key, entry = _resolve_call(lhs, rhs, overlays, log_lookups, **operands, **kernel_kwargs)
        keys.append(key)
        hits.append(entry is not None)
        if entry is None:
            configs.append(None)
            continue
        tiling = _tiling_kwargs(entry)
        config.tile_k, config.tile_m = tiling.pop("lhs_matmul_tile_shape_logical")
        _, config.tile_n = tiling.pop("rhs_matmul_tile_shape_logical")
        for name, value in tiling.items():
            setattr(config, name, value)
        configs.append(config)
    _dump_call(
        "matmul_mxfp8_backward",
        {
            "output_grad": output_grad,
            "weights": weights,
            "input_activation": input_activation,
            "output_grad_scales": output_grad_scales,
            "weight_scales": weight_scales,
            "input_scales": input_scales,
        },
        dict(
            kernel_kwargs,
            output_grad_is_swizzled=output_grad_is_swizzled,
            weights_is_swizzled=weights_is_swizzled,
            input_is_swizzled=input_is_swizzled,
            weights_is_f_by_k=weights_is_f_by_k,
            input_is_f_by_k=input_is_f_by_k,
            disable_dma_transpose=disable_dma_transpose,
        ),
        keys,
        hits,
    )
    return {"input_grad_config": configs[0], "weight_grad_config": configs[1]}
