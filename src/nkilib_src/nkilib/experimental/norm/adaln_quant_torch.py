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

"""PyTorch reference for the AdaLN-Quant kernel.

Defines the fused semantics ``Quantize(Norm(x) * mul + add)`` used as ground truth for the kernel,
rounding to bf16 at the points where the kernel stores a bf16 tile (on the RMSNorm path, ``x * mul``
is rounded before the per-token scale).
"""

from __future__ import annotations

import neuron_dtypes as dt
import nki.language as nl
import numpy as np
import torch

from ...core.utils.common_types import DtypeMode, NormType, QuantizationType
from ...core.utils.kernel_helpers import get_max_positive_value_for_dtype
from .adaln_quant import _LOWER_BOUND_DISABLED_MAX, AdaLNQuantKernelArgs

_MIN_DEQUANT_SCALE = 1e-6


def _round_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round a float32 array to bf16 and return it as float32."""
    return dt.static_cast(dt.static_cast(x, nl.bfloat16), np.float32)


def adaln_quant_torch_ref(
    hidden: torch.Tensor,
    kargs: AdaLNQuantKernelArgs,
    mul: torch.Tensor | None = None,
    add: torch.Tensor | None = None,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> dict[str, np.ndarray | None]:
    """Reference for ``adaln_quant_kernel``.

    Computes ``x = residual + gate * hidden`` (fused gated residual add; identity when ``residual``
    is ``None``), then ``y = Norm(x) * mul + add``, then quantizes.

    Arithmetic is fp32. For a bf16 ``hidden`` the reference rounds to bf16 wherever the kernel stores
    a compute-dtype tile: after the residual sum, after ``Norm(x)``, after ``* mul``, after ``+ add``
    and after the ROW clip. RMSNorm with ``mul`` follows the kernel's order, ``(x * mul) * inv_rms``,
    rounding after each multiply. The norm statistics, the gated product and the quantization scale stay fp32,
    as in the kernel. An fp32 ``hidden`` is not rounded.

    Args:
        hidden (torch.Tensor): ``[..., H]`` input. When ``residual`` is given this is the sub-layer
            output being gated and added onto the residual.
        kargs (AdaLNQuantKernelArgs): Norm type, quantization type (NONE or ROW), ``eps``, and the
            ROW-quant clip ``lower_bound`` (values at or below 1e-6 disable it, as in the kernel).
        mul (torch.Tensor): ``[H]`` or broadcastable multiplicative modulation, or ``None``.
        add (torch.Tensor): ``[H]`` or broadcastable additive modulation, or ``None``.
        dtype_mode (DtypeMode): FP8 range: ``OCP`` -> 448 (e4m3fn), ``NON_OCP`` -> 240 (e4m3). Must
            already be resolved; tests resolve ``AUTO`` from the platform target.
        residual (torch.Tensor): ``[..., H]`` residual added to ``gate * hidden`` before the norm.
            ``None`` disables the fused add (plain ``Norm(hidden)`` semantics).
        gate (torch.Tensor): ``[H]`` / ``[1, H]`` / ``[B, 1, H]`` multiplier applied to ``hidden``
            before the residual add, or ``None`` (plain add). Ignored when ``residual`` is ``None``.

    Returns:
        dict with:
          - ``"y"``: ``[..., H]`` fp32 normalized+modulated activations (pre-quant).
          - ``"quant"``: ``[..., H]`` fp8 codes for ROW (``float8_e4m3fn`` for ``OCP``, ``float8_e4m3``
            otherwise), else ``None``.
          - ``"dequant_scale"``: ``[..., 1]`` fp32 per-row dequant scale for ROW, else ``None``.
          - ``"residual_out"``: ``[..., H]`` fp32 ``residual + gate * hidden`` (the fused add's
            un-normalized result, i.e. the block's carried residual), or ``None`` when ``residual``
            is ``None``.
    """
    eps = kargs.eps
    lower_bound = kargs.lower_bound
    round_tile = _round_to_bf16 if hidden.dtype == torch.bfloat16 else (lambda a: a)
    x = hidden.detach().to(torch.float32).numpy()

    residual_out = None
    if residual != None:
        # Fused gated residual add, in fp32, before normalization: x = residual + gate * hidden.
        gated = x
        if gate != None:
            gated = gated * gate.detach().to(torch.float32).numpy()
        x = round_tile(residual.detach().to(torch.float32).numpy() + gated)
        residual_out = x

    if kargs.norm_type == NormType.LAYER_NORM:
        mean = x.mean(axis=-1, keepdims=True)
        var = np.mean(np.square(x - mean), axis=-1, keepdims=True)
        xhat = (x - mean) / np.sqrt(var + eps)
    elif kargs.norm_type == NormType.RMS_NORM:
        rms = np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + eps)
        if mul != None:
            # The kernel applies mul before the per-token scale on the RMSNorm path.
            xhat = round_tile(x * mul.detach().to(torch.float32).numpy()) / rms
        else:
            xhat = x / rms
    elif kargs.norm_type == NormType.NO_NORM:
        xhat = x
    else:
        raise ValueError(f"unsupported norm_type {kargs.norm_type!r}")

    # Keep mul/add in their native shape ([H], [1, H] or per-batch [B, 1, H]) so they broadcast
    # against ``x``; flattening a per-batch [B, 1, H] to [B * H] would break B > 1.
    y = round_tile(xhat)
    if mul != None and kargs.norm_type != NormType.RMS_NORM:
        y = round_tile(y * mul.detach().to(torch.float32).numpy())
    if add != None:
        y = round_tile(y + add.detach().to(torch.float32).numpy())

    result: dict[str, np.ndarray | None] = {
        "y": y.astype(np.float32),
        "quant": None,
        "dequant_scale": None,
        "residual_out": residual_out,
    }

    if kargs.quantization_type == QuantizationType.NONE:
        return result

    quant_dtype = nl.float8_e4m3fn if dtype_mode == DtypeMode.OCP else nl.float8_e4m3
    fp8_range = get_max_positive_value_for_dtype(quant_dtype)

    if kargs.quantization_type == QuantizationType.ROW:
        yq = y
        amax = np.abs(yq).max(axis=-1, keepdims=True)
        if lower_bound > _LOWER_BOUND_DISABLED_MAX:
            amax = np.clip(amax, a_min=None, a_max=lower_bound)
            yq = round_tile(np.clip(yq, a_min=-lower_bound, a_max=lower_bound))
        dequant_scale = np.maximum(amax / fp8_range, _MIN_DEQUANT_SCALE)
        # Multiply by the reciprocal scale, as the kernel does, then round to the output fp8 dtype.
        result["quant"] = dt.static_cast(yq * np.reciprocal(dequant_scale), quant_dtype)
        result["dequant_scale"] = dt.static_cast(dequant_scale, np.float32)
        return result

    raise ValueError(f"unsupported quantization_type {kargs.quantization_type!r}")
