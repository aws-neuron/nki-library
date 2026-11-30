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
This module implements a fused Adam/AdamW/AMSGrad optimizer kernel with SPMD tiling and Scalar Engine fusion.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil


@nki.jit
def adam_kernel(
    param_ptr: nl.NkiTensor,
    grad_ptr: nl.NkiTensor,
    exp_avg_ptr: nl.NkiTensor,
    exp_avg_sq_ptr: nl.NkiTensor,
    max_exp_avg_sq_ptr: nl.NkiTensor | None,
    step_size_ptr: nl.NkiTensor,
    inv_bc2_sqrt_ptr: nl.NkiTensor,
    wd_factor_ptr: nl.NkiTensor,
    numel: int,
    beta1: float,
    beta2: float,
    eps: float,
    amsgrad: bool = False,
):
    """
    Adam optimizer kernel with L2 regularization.

    This kernel implements the Adam optimizer with L2 weight regularization.
    For decoupled weight decay (AdamW), use adamw_kernel instead.

    TODO: Specify intended usage range (e.g., parameter count, batch size)

    Dimensions:
        N: Total number of elements in the parameter tensor (numel)
        ...: Any tensor shape containing N elements; all optimizer buffers share this shape
        P_MAX: Partition dimension size (128)

    Args:
        param_ptr (nl.NkiTensor): [...], Parameter tensor on HBM
        grad_ptr (nl.NkiTensor): [...], Gradient tensor on HBM
        exp_avg_ptr (nl.NkiTensor): [...], First moment estimate tensor on HBM
        exp_avg_sq_ptr (nl.NkiTensor): [...], Second moment estimate tensor on HBM
        max_exp_avg_sq_ptr (nl.NkiTensor): [...], Max second moment tensor on HBM (AMSGrad only)
        step_size_ptr (nl.NkiTensor): [P_MAX, 1], Bias-corrected step size on HBM
        inv_bc2_sqrt_ptr (nl.NkiTensor): [P_MAX, 1], Inverse bias correction sqrt on HBM
        wd_factor_ptr (nl.NkiTensor): [P_MAX, 1], Weight decay coefficient (lambda) on HBM
        numel (int): Number of elements in the parameter tensor
        beta1 (float): First moment decay factor (typically 0.9)
        beta2 (float): Second moment decay factor (typically 0.999)
        eps (float): Epsilon for numerical stability (typically 1e-8)
        amsgrad (bool): If True, use AMSGrad variant (default: False)

    Returns:
        param_out (nl.NkiTensor): [...], Updated parameter tensor on HBM
        exp_avg_out (nl.NkiTensor): [...], Updated first moment tensor on HBM
        exp_avg_sq_out (nl.NkiTensor): [...], Updated second moment tensor on HBM
        max_exp_avg_sq_out (nl.NkiTensor): [...], Updated max second moment (if amsgrad=True)

    Notes:
        - Uses L2 regularization: grad = grad + lambda * param
        - For decoupled weight decay (AdamW), use adamw_kernel instead
        - FP16 tensors compute in FP32 SBUF and store back in FP16.
          BF16 and FP32 tensors compute in SBUF tiles of their own dtype.
        - FP32 parameters and gradients also support BF16 moment tensors.
          All active moments, including AMSGrad when enabled, must share one dtype.
          Moments compute in FP32 and retain their input dtype on output.

    Pseudocode:
        # Adam with L2 regularization
        grad = grad + wd_factor * param
        exp_avg = lerp(exp_avg, grad, 1 - beta1)
        # lerp as in torch.lerp: exp_avg + w * (grad - exp_avg) if w < 0.5,
        # else grad - (1 - w) * (grad - exp_avg)
        exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
        denom = sqrt(exp_avg_sq) * inv_bc2_sqrt + eps
        update = exp_avg / denom * step_size
        param = param - update
    """
    _validate_adam_inputs(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        step_size_ptr,
        inv_bc2_sqrt_ptr,
        wd_factor_ptr,
        numel,
        beta1,
        beta2,
        eps,
        amsgrad,
    )
    return _adam_kernel_impl(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        step_size_ptr,
        inv_bc2_sqrt_ptr,
        wd_factor_ptr,
        numel,
        beta1,
        beta2,
        eps,
        decoupled_wd=False,
        amsgrad=amsgrad,
    )


@nki.jit
def adamw_kernel(
    param_ptr: nl.NkiTensor,
    grad_ptr: nl.NkiTensor,
    exp_avg_ptr: nl.NkiTensor,
    exp_avg_sq_ptr: nl.NkiTensor,
    max_exp_avg_sq_ptr: nl.NkiTensor | None,
    step_size_ptr: nl.NkiTensor,
    inv_bc2_sqrt_ptr: nl.NkiTensor,
    wd_factor_ptr: nl.NkiTensor,
    numel: int,
    beta1: float,
    beta2: float,
    eps: float,
    amsgrad: bool = False,
):
    """
    AdamW optimizer kernel with decoupled weight decay.

    This kernel implements the AdamW optimizer with decoupled weight decay.
    For L2 regularization (Adam), use adam_kernel instead.

    TODO: Specify intended usage range (e.g., parameter count, batch size)

    Dimensions:
        N: Total number of elements in the parameter tensor (numel)
        ...: Any tensor shape containing N elements; all optimizer buffers share this shape
        P_MAX: Partition dimension size (128)

    Args:
        param_ptr (nl.NkiTensor): [...], Parameter tensor on HBM
        grad_ptr (nl.NkiTensor): [...], Gradient tensor on HBM
        exp_avg_ptr (nl.NkiTensor): [...], First moment estimate tensor on HBM
        exp_avg_sq_ptr (nl.NkiTensor): [...], Second moment estimate tensor on HBM
        max_exp_avg_sq_ptr (nl.NkiTensor): [...], Max second moment tensor on HBM (AMSGrad only)
        step_size_ptr (nl.NkiTensor): [P_MAX, 1], Bias-corrected step size on HBM
        inv_bc2_sqrt_ptr (nl.NkiTensor): [P_MAX, 1], Inverse bias correction sqrt on HBM
        wd_factor_ptr (nl.NkiTensor): [P_MAX, 1], Weight decay factor (1 - lr*lambda) on HBM
        numel (int): Number of elements in the parameter tensor
        beta1 (float): First moment decay factor (typically 0.9)
        beta2 (float): Second moment decay factor (typically 0.999)
        eps (float): Epsilon for numerical stability (typically 1e-8)
        amsgrad (bool): If True, use AMSGrad variant (default: False)

    Returns:
        param_out (nl.NkiTensor): [...], Updated parameter tensor on HBM
        exp_avg_out (nl.NkiTensor): [...], Updated first moment tensor on HBM
        exp_avg_sq_out (nl.NkiTensor): [...], Updated second moment tensor on HBM
        max_exp_avg_sq_out (nl.NkiTensor): [...], Updated max second moment (if amsgrad=True)

    Notes:
        - Uses decoupled weight decay: param = param * wd_factor - update
        - For L2 regularization (Adam), use adam_kernel instead
        - FP16 tensors compute in FP32 SBUF and store back in FP16.
          BF16 and FP32 tensors compute in SBUF tiles of their own dtype.
        - FP32 parameters and gradients also support BF16 moment tensors.
          All active moments, including AMSGrad when enabled, must share one dtype.
          Moments compute in FP32 and retain their input dtype on output.

    Pseudocode:
        # AdamW with decoupled weight decay
        exp_avg = lerp(exp_avg, grad, 1 - beta1)
        # lerp as in torch.lerp: exp_avg + w * (grad - exp_avg) if w < 0.5,
        # else grad - (1 - w) * (grad - exp_avg)
        exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
        denom = sqrt(exp_avg_sq) * inv_bc2_sqrt + eps
        update = exp_avg / denom * step_size
        param = param * wd_factor - update
    """
    _validate_adam_inputs(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        step_size_ptr,
        inv_bc2_sqrt_ptr,
        wd_factor_ptr,
        numel,
        beta1,
        beta2,
        eps,
        amsgrad,
    )
    return _adam_kernel_impl(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        step_size_ptr,
        inv_bc2_sqrt_ptr,
        wd_factor_ptr,
        numel,
        beta1,
        beta2,
        eps,
        decoupled_wd=True,
        amsgrad=amsgrad,
    )


# Tile widths in elements per partition. The pipelined tile loop keeps three tiles in SBUF: the next tile's loads
# (parameter, gradient, two moments), the current tile's front half (those and its temporaries) and the previous
# tile's back half; AMSGrad adds a max-moment tile to each. FP16 inputs compute in FP32 SBUF and use the FP32 width.
_F_SIZE_BF16 = 4096
_F_SIZE_F32 = 2048


def _validate_adam_inputs(
    param_ptr: nl.NkiTensor,
    grad_ptr: nl.NkiTensor,
    exp_avg_ptr: nl.NkiTensor,
    exp_avg_sq_ptr: nl.NkiTensor,
    max_exp_avg_sq_ptr: nl.NkiTensor | None,
    step_size_ptr: nl.NkiTensor,
    inv_bc2_sqrt_ptr: nl.NkiTensor,
    wd_factor_ptr: nl.NkiTensor,
    numel: int,
    beta1: float,
    beta2: float,
    eps: float,
    amsgrad: bool,
):
    """Validate the public Adam and AdamW input contract before tiling."""
    kernel_assert(numel > 0, f"numel must be positive, got {numel}")
    kernel_assert(param_ptr.size == numel, f"param_ptr size {param_ptr.size} must equal numel {numel}")
    kernel_assert(
        param_ptr.dtype == nl.float16 or param_ptr.dtype == nl.bfloat16 or param_ptr.dtype == nl.float32,
        f"param_ptr dtype must be float16, bfloat16, or float32, got {param_ptr.dtype}",
    )
    kernel_assert(grad_ptr.shape == param_ptr.shape, f"grad_ptr shape {grad_ptr.shape} must equal {param_ptr.shape}")
    kernel_assert(
        exp_avg_ptr.shape == param_ptr.shape, f"exp_avg_ptr shape {exp_avg_ptr.shape} must equal {param_ptr.shape}"
    )
    kernel_assert(
        exp_avg_sq_ptr.shape == param_ptr.shape,
        f"exp_avg_sq_ptr shape {exp_avg_sq_ptr.shape} must equal {param_ptr.shape}",
    )
    # TODO: Audit caller requirements before extending mixed-precision support to:
    # - FP32 parameters/moments with BF16 or FP16 gradients.
    # - BF16 or FP16 parameters/gradients with FP32 moments.
    # Define master-weight ownership in the caller; select FP32 computation and
    # matching tile sizes independently of storage dtype, and preserve output dtypes.
    # Add multi-step numerical and storage-dtype tests, including AMSGrad and tiny
    # gradients, and validate on hardware before relaxing these dtype checks.
    kernel_assert(grad_ptr.dtype == param_ptr.dtype, f"grad_ptr dtype {grad_ptr.dtype} must equal {param_ptr.dtype}")
    kernel_assert(
        exp_avg_ptr.dtype == param_ptr.dtype or (param_ptr.dtype == nl.float32 and exp_avg_ptr.dtype == nl.bfloat16),
        f"exp_avg_ptr dtype {exp_avg_ptr.dtype} must equal {param_ptr.dtype}, or be bfloat16 for float32 parameters",
    )
    kernel_assert(
        exp_avg_sq_ptr.dtype == exp_avg_ptr.dtype,
        f"exp_avg_sq_ptr dtype {exp_avg_sq_ptr.dtype} must equal exp_avg_ptr dtype {exp_avg_ptr.dtype}",
    )
    if amsgrad:
        kernel_assert(
            max_exp_avg_sq_ptr.shape == param_ptr.shape,
            f"max_exp_avg_sq_ptr shape {max_exp_avg_sq_ptr.shape} must equal {param_ptr.shape}",
        )
        kernel_assert(
            max_exp_avg_sq_ptr.dtype == exp_avg_ptr.dtype,
            f"max_exp_avg_sq_ptr dtype {max_exp_avg_sq_ptr.dtype} must equal exp_avg_ptr dtype {exp_avg_ptr.dtype}",
        )

    scalar_shape = (nl.tile_size.pmax, 1)
    kernel_assert(
        step_size_ptr.shape == scalar_shape, f"step_size_ptr shape {step_size_ptr.shape} must equal {scalar_shape}"
    )
    kernel_assert(
        inv_bc2_sqrt_ptr.shape == scalar_shape,
        f"inv_bc2_sqrt_ptr shape {inv_bc2_sqrt_ptr.shape} must equal {scalar_shape}",
    )
    kernel_assert(
        wd_factor_ptr.shape == scalar_shape, f"wd_factor_ptr shape {wd_factor_ptr.shape} must equal {scalar_shape}"
    )
    kernel_assert(
        step_size_ptr.dtype == inv_bc2_sqrt_ptr.dtype,
        f"step_size_ptr dtype {step_size_ptr.dtype} must equal {inv_bc2_sqrt_ptr.dtype}",
    )
    kernel_assert(
        step_size_ptr.dtype == wd_factor_ptr.dtype,
        f"step_size_ptr dtype {step_size_ptr.dtype} must equal {wd_factor_ptr.dtype}",
    )
    kernel_assert(0.0 <= beta1 < 1.0, f"beta1 must be in [0, 1), got {beta1}")
    kernel_assert(0.0 <= beta2 < 1.0, f"beta2 must be in [0, 1), got {beta2}")
    kernel_assert(eps >= 0.0, f"eps must be nonnegative, got {eps}")


def _scalar_rows(scalar: nl.NkiTensor, parts: int) -> nl.NkiTensor:
    """The first `parts` partitions of a [P_MAX, 1] scalar tensor (all of it for a full tile)."""
    return scalar if parts == nl.tile_size.pmax else scalar[0:parts, 0:1]


def _adam_tile_load(
    ptrs: tuple,
    shape: tuple[int, int],
    access_pattern: list[list[int]],
    offset: int,
    amsgrad: bool,
) -> list[nl.NkiTensor]:
    """
    Load one tile of the parameter, gradient and moments from HBM into SBUF.

    FP16 HBM tensors are loaded into FP32 SBUF tiles and rounded back to FP16 on store. BF16 and FP32 tiles keep
    the parameter's dtype; BF16 moments of FP32 parameters are loaded into FP32 tiles.

    Args:
        ptrs (tuple): param_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr and max_exp_avg_sq_ptr on HBM
        shape (tuple[int, int]): SBUF tile shape
        access_pattern (list[list[int]]): HBM access pattern of the tile
        offset (int): HBM element offset of the tile
        amsgrad (bool): If True, also load the max second moment

    Returns:
        list[nl.NkiTensor]: param, grad, exp_avg, exp_avg_sq (and max_exp_avg_sq) SBUF tiles
    """
    param_ptr = ptrs[0]
    tile_dtype = nl.float32 if param_ptr.dtype == nl.float16 else param_ptr.dtype
    tiles = []
    for ptr in ptrs[:4] + (ptrs[4:5] if amsgrad else ()):
        tile = nl.ndarray(shape, dtype=tile_dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=ptr.ap(access_pattern, offset))
        tiles.append(tile)
    return tiles


def _adam_tile_front(
    tiles: list[nl.NkiTensor],
    exp_avg_out: nl.NkiTensor,
    exp_avg_sq_out: nl.NkiTensor,
    max_exp_avg_sq_out: nl.NkiTensor,
    access_pattern: list[list[int]],
    offset: int,
    inv_bc2_sqrt: nl.NkiTensor,
    weight_decay: nl.NkiTensor,
    beta1: float,
    beta2: float,
    eps: float,
    one_minus_beta1: float,
    one_minus_beta2: float,
    decoupled_wd: bool,
    amsgrad: bool,
):
    """
    First half of one tile's update: the moments, their stores, and the reciprocal of the denominator.

    The lerp difference, beta2 * exp_avg_sq and the denominator each get a tile of their own, so that no instruction
    waits for another engine to finish reading a tile it would overwrite.

    Args:
        tiles (list[nl.NkiTensor]): SBUF tiles from _adam_tile_load
        exp_avg_out (nl.NkiTensor): [...], Output first moment on HBM
        exp_avg_sq_out (nl.NkiTensor): [...], Output second moment on HBM
        max_exp_avg_sq_out (nl.NkiTensor): [...], Output max second moment on HBM (AMSGrad only)
        access_pattern (list[list[int]]): HBM access pattern of the tile
        offset (int): HBM element offset of the tile
        inv_bc2_sqrt (nl.NkiTensor): [tile partitions, 1], Inverse bias correction sqrt in SBUF
        weight_decay (nl.NkiTensor): [tile partitions, 1], Weight decay factor in SBUF
        beta1 (float): First moment decay factor
        beta2 (float): Second moment decay factor
        eps (float): Epsilon for numerical stability
        one_minus_beta1 (float): 1 - beta1
        one_minus_beta2 (float): 1 - beta2
        decoupled_wd (bool): If True, AdamW (no L2 term)
        amsgrad (bool): If True, use AMSGrad variant

    Returns:
        tuple: param, grad, exp_avg and the reciprocal denominator, for _adam_tile_back
    """
    param, grad, exp_avg, exp_avg_sq = tiles[:4]
    if not decoupled_wd:
        nisa.scalar_tensor_tensor(
            dst=grad, data=param, op0=nl.multiply, operand0=weight_decay, op1=nl.add, operand1=grad
        )

    # First moment as torch.lerp(exp_avg, grad, weight=1 - beta1), without the bias of fp32
    # beta1 + (1 - beta1) != 1. Like torch.lerp, start from the endpoint nearer the result:
    # with weight >= 0.5, exp_avg + weight * (grad - exp_avg) loses grad when |grad| << |exp_avg|.
    diff = nl.ndarray(exp_avg.shape, dtype=exp_avg.dtype, buffer=nl.sbuf)
    if one_minus_beta1 >= 0.5:
        # exp_avg = grad + beta1 * (exp_avg - grad)
        nisa.tensor_tensor(dst=diff, data1=exp_avg, data2=grad, op=nl.subtract)
        nisa.scalar_tensor_tensor(dst=exp_avg, data=diff, op0=nl.multiply, operand0=beta1, op1=nl.add, operand1=grad)
    else:
        # exp_avg = exp_avg + (1 - beta1) * (grad - exp_avg)
        nisa.tensor_tensor(dst=diff, data1=grad, data2=exp_avg, op=nl.subtract)
        nisa.scalar_tensor_tensor(
            dst=exp_avg, data=diff, op0=nl.multiply, operand0=one_minus_beta1, op1=nl.add, operand1=exp_avg
        )
    nisa.dma_copy(dst=exp_avg_out.ap(access_pattern, offset), src=exp_avg)

    # Second moment: exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2. grad^2 is a Scalar Engine square, so
    # the Vector Engine, which bounds the kernel, has one instruction less per tile.
    exp_avg_sq_scaled = nl.ndarray(exp_avg.shape, dtype=exp_avg.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=exp_avg_sq_scaled, data=exp_avg_sq, op0=nl.multiply, operand0=beta2, engine=nisa.scalar_engine
    )
    grad_sq = nl.ndarray(exp_avg.shape, dtype=exp_avg.dtype, buffer=nl.sbuf)
    nisa.activation(dst=grad_sq, op=nl.square, data=grad)
    nisa.scalar_tensor_tensor(
        dst=exp_avg_sq, data=grad_sq, op0=nl.multiply, operand0=one_minus_beta2, op1=nl.add, operand1=exp_avg_sq_scaled
    )
    nisa.dma_copy(dst=exp_avg_sq_out.ap(access_pattern, offset), src=exp_avg_sq)

    denom_src = exp_avg_sq
    if amsgrad:
        max_exp_avg_sq = tiles[4]
        nisa.tensor_tensor(dst=max_exp_avg_sq, data1=max_exp_avg_sq, data2=exp_avg_sq, op=nl.maximum)
        nisa.dma_copy(dst=max_exp_avg_sq_out.ap(access_pattern, offset), src=max_exp_avg_sq)
        denom_src = max_exp_avg_sq

    # recip = 1 / (sqrt(denom_src) * inv_bc2_sqrt + eps)
    # The Scalar Engine sqrt (activation table) is hundreds of fp32 ulp off over the range of
    # exp_avg_sq, but rounds correctly to bf16 for 1e-24 <= v <= 1e24. FP32 tiles (FP32 and FP16
    # state) use the correctly rounded GpSimd sqrt where it exists (NeuronCore-v4 and later).
    recip = nl.ndarray(exp_avg.shape, dtype=exp_avg.dtype, buffer=nl.sbuf)
    if recip.dtype == nl.float32 and nisa.get_nc_version() >= nisa.nc_version.gen4:
        nisa.activation(dst=recip, op=nl.sqrt, data=denom_src, engine=nisa.engine.gpsimd)
    else:
        nisa.activation(dst=recip, op=nl.sqrt, data=denom_src)
    nisa.tensor_scalar(
        dst=recip,
        data=recip,
        op0=nl.multiply,
        operand0=inv_bc2_sqrt,
        op1=nl.add,
        operand1=eps,
        engine=nisa.scalar_engine,
    )
    # Vector Engine reciprocal: correctly rounded fp32 (the activation table is ~15-25 ulp off).
    nisa.reciprocal(dst=recip, data=recip)
    return param, grad, exp_avg, recip


def _adam_tile_back(
    front: tuple,
    param_out: nl.NkiTensor,
    access_pattern: list[list[int]],
    offset: int,
    step_size: nl.NkiTensor,
    weight_decay: nl.NkiTensor,
    decoupled_wd: bool,
):
    """
    Second half of one tile's update: the parameter update and its store.

    Args:
        front (tuple): param, grad, exp_avg and the reciprocal denominator from _adam_tile_front
        param_out (nl.NkiTensor): [...], Output parameter tensor on HBM
        access_pattern (list[list[int]]): HBM access pattern of the tile
        offset (int): HBM element offset of the tile
        step_size (nl.NkiTensor): [tile partitions, 1], Bias-corrected step size in SBUF
        weight_decay (nl.NkiTensor): [tile partitions, 1], Weight decay factor in SBUF
        decoupled_wd (bool): If True, AdamW decoupled weight decay
    """
    param, grad, exp_avg, recip = front
    # update = exp_avg * recip * step_size, into the gradient's tile
    nisa.tensor_tensor(dst=grad, data1=exp_avg, data2=recip, op=nl.multiply)
    nisa.tensor_scalar(dst=grad, data=grad, op0=nl.multiply, operand0=step_size, engine=nisa.scalar_engine)

    # param_new: AdamW decoupled decay param = param * weight_decay - update; Adam: param = param - update
    if decoupled_wd:
        nisa.scalar_tensor_tensor(
            dst=param, data=param, op0=nl.multiply, operand0=weight_decay, op1=nl.subtract, operand1=grad
        )
    else:
        nisa.tensor_tensor(dst=param, data1=param, data2=grad, op=nl.subtract)
    nisa.dma_copy(dst=param_out.ap(access_pattern, offset), src=param)


def _adam_kernel_impl(
    param_ptr: nl.NkiTensor,
    grad_ptr: nl.NkiTensor,
    exp_avg_ptr: nl.NkiTensor,
    exp_avg_sq_ptr: nl.NkiTensor,
    max_exp_avg_sq_ptr: nl.NkiTensor | None,
    step_size_ptr: nl.NkiTensor,
    inv_bc2_sqrt_ptr: nl.NkiTensor,
    wd_factor_ptr: nl.NkiTensor,
    numel: int,
    beta1: float,
    beta2: float,
    eps: float,
    decoupled_wd: bool,
    amsgrad: bool,
):
    """
    Internal implementation for Adam/AdamW/AMSGrad optimizer kernel with SPMD tiling and a pipelined tile loop.

    This kernel implements the Adam optimizer family (Adam, AdamW, AMSGrad) with SPMD parallelization across
    2 cores. It uses flat memory access patterns via .ap(). Each tile's update is split into a front half (moments,
    their stores, reciprocal denominator) and a back half (parameter update and store), and the tile loop is
    unrolled at trace time as loads of tile k + 1, front half of tile k, back half of tile k - 1, so that the
    Scalar and Vector engines each have a neighbouring tile's independent work queued while they wait on each
    other within a tile.

    TODO: Specify intended usage range (e.g., parameter count, batch size)

    Dimensions:
        N: Total number of elements in the parameter tensor (numel)
        ...: Any tensor shape containing N elements; all optimizer buffers share this shape
        P_MAX: Partition dimension size (128)

    Args:
        param_ptr (nl.NkiTensor): [...], Parameter tensor on HBM
        grad_ptr (nl.NkiTensor): [...], Gradient tensor on HBM
        exp_avg_ptr (nl.NkiTensor): [...], First moment estimate tensor on HBM
        exp_avg_sq_ptr (nl.NkiTensor): [...], Second moment estimate tensor on HBM
        max_exp_avg_sq_ptr (nl.NkiTensor): [...], Max second moment tensor on HBM (AMSGrad only)
        step_size_ptr (nl.NkiTensor): [P_MAX, 1], Bias-corrected step size on HBM
        inv_bc2_sqrt_ptr (nl.NkiTensor): [P_MAX, 1], Inverse bias correction sqrt on HBM
        wd_factor_ptr (nl.NkiTensor): [P_MAX, 1], Weight decay factor on HBM
        numel (int): Number of elements in the parameter tensor
        beta1 (float): First moment decay factor (typically 0.9)
        beta2 (float): Second moment decay factor (typically 0.999)
        eps (float): Epsilon for numerical stability (typically 1e-8)
        decoupled_wd (bool): If True, use AdamW decoupled weight decay; else Adam L2 reg
        amsgrad (bool): If True, use AMSGrad variant with max second moment

    Returns:
        param_out (nl.NkiTensor): [...], Updated parameter tensor on HBM
        exp_avg_out (nl.NkiTensor): [...], Updated first moment tensor on HBM
        exp_avg_sq_out (nl.NkiTensor): [...], Updated second moment tensor on HBM
        max_exp_avg_sq_out (nl.NkiTensor): [...], Updated max second moment tensor on HBM (if amsgrad=True)

    Notes:
        - SPMD parallelization splits work across num_programs cores
        - Scalar tensors (step_size, inv_bc2_sqrt, wd_factor) have shape [P_MAX, 1]
        - FP16 inputs use FP32 SBUF arithmetic; HBM parameters and optimizer
          state remain FP16. BF16 and FP32 tiles keep the parameter's dtype.
        - For AdamW (decoupled_wd=True): param = param * wd_factor - update
        - For Adam (decoupled_wd=False): grad = grad + wd_factor * param, then param = param - update
        - AMSGrad uses max(max_exp_avg_sq, exp_avg_sq) as denominator

    Pseudocode:
        # Variable naming conventions:
        # param = parameter tensor
        # grad = gradient tensor
        # exp_avg = first moment estimate (m_t = E[grad])
        # exp_avg_sq = second moment estimate (v_t = E[grad^2])
        # max_exp_avg_sq = running max of v_t (AMSGrad only, v_hat_t)
        # step_size = lr / (1 - beta1^t), bias-corrected learning rate
        # inv_bc2_sqrt = 1 / sqrt(1 - beta2^t), bias correction for v_t
        # wd_factor = weight decay factor: (1 - lr*lambda) for AdamW, lambda for Adam

        one_minus_beta1 = 1.0 - beta1
        one_minus_beta2 = 1.0 - beta2

        # SPMD split work across cores
        per_core = div_ceil(numel, num_cores)
        core_base = core_id * per_core
        core_n = min(per_core, numel - core_base)

        def front(tile):
            # Adam L2 regularization (if not decoupled)
            if not decoupled_wd:
                grad = grad + wd_factor * param
            # torch.lerp(exp_avg, grad, 1 - beta1), starting from the endpoint nearer the result
            # (beta1 is a trace-time constant)
            if one_minus_beta1 >= 0.5:
                exp_avg = grad + beta1 * (exp_avg - grad)
            else:
                exp_avg = exp_avg + one_minus_beta1 * (grad - exp_avg)
            exp_avg_sq = beta2 * exp_avg_sq + one_minus_beta2 * grad^2
            store(exp_avg, exp_avg_sq)
            if amsgrad:
                max_exp_avg_sq = max(max_exp_avg_sq, exp_avg_sq)
                store(max_exp_avg_sq)
            recip = 1 / (sqrt(denom_src) * inv_bc2_sqrt + eps)   # denom_src: max_exp_avg_sq or exp_avg_sq

        def back(tile):
            update = exp_avg * recip * step_size
            param = param * wd_factor - update if decoupled_wd else param - update
            store(param)

        # Full tiles, then the tail as one [tail, 1] tile; loads promote FP16 inputs to FP32
        load(tile 0)
        for k in range(num_tiles):
            load(tile k + 1)
            front(tile k)
            back(tile k - 1)
        back(last tile)
    """
    P_MAX = nl.tile_size.pmax
    one_minus_beta1 = 1.0 - beta1
    one_minus_beta2 = 1.0 - beta2

    param_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
    exp_avg_out = nl.ndarray(param_ptr.shape, dtype=exp_avg_ptr.dtype, buffer=nl.shared_hbm)
    exp_avg_sq_out = nl.ndarray(param_ptr.shape, dtype=exp_avg_sq_ptr.dtype, buffer=nl.shared_hbm)
    max_exp_avg_sq_out = nl.ndarray(
        param_ptr.shape, dtype=max_exp_avg_sq_ptr.dtype if amsgrad else param_ptr.dtype, buffer=nl.shared_hbm
    )

    # Load scalar tensors (shape [P_MAX, 1], same value across all partitions)
    step_size = nl.ndarray(step_size_ptr.shape, dtype=step_size_ptr.dtype, buffer=nl.sbuf)
    inv_bc2_sqrt = nl.ndarray(inv_bc2_sqrt_ptr.shape, dtype=inv_bc2_sqrt_ptr.dtype, buffer=nl.sbuf)
    weight_decay = nl.ndarray(wd_factor_ptr.shape, dtype=wd_factor_ptr.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=step_size, src=step_size_ptr)
    nisa.dma_copy(dst=inv_bc2_sqrt, src=inv_bc2_sqrt_ptr)
    nisa.dma_copy(dst=weight_decay, src=wd_factor_ptr)

    f_size = _F_SIZE_F32 if param_ptr.dtype == nl.float32 or param_ptr.dtype == nl.float16 else _F_SIZE_BF16
    tile_size = P_MAX * f_size

    # SPMD split
    num_progs = nl.num_programs(0)
    prog_id = nl.program_id(0)
    per_prog = div_ceil(numel, num_progs)
    core_base = prog_id * per_prog
    core_n = min(per_prog, numel - core_base)
    core_n_partitions, tail = divmod(core_n, P_MAX)
    core_n_aligned = core_n_partitions * P_MAX
    num_tiles = div_ceil(core_n_aligned, tile_size)

    # (shape, access pattern, HBM offset, partitions) of each tile of this program: full tiles, then the tail
    tile_specs = []
    for tile_idx in range(num_tiles):
        masked_f = min(f_size, (core_n_aligned - tile_idx * tile_size) // P_MAX)
        tile_specs.append(
            ((P_MAX, masked_f), [[masked_f, P_MAX], [1, masked_f]], core_base + tile_idx * tile_size, P_MAX)
        )
    if tail > 0:
        tile_specs.append(((tail, 1), [[1, tail], [1, 1]], core_base + core_n_aligned, tail))

    ptrs = (param_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, max_exp_avg_sq_ptr)

    # Software-pipelined tile loop, unrolled at trace time (see the docstring)
    loaded = None
    if tile_specs:
        first_shape, first_ap, first_offset, _ = tile_specs[0]
        loaded = _adam_tile_load(ptrs, first_shape, first_ap, first_offset, amsgrad)
    pending = None
    for spec_idx in range(len(tile_specs)):
        shape, access_pattern, offset, parts = tile_specs[spec_idx]
        next_loaded = None
        if spec_idx + 1 < len(tile_specs):
            next_shape, next_ap, next_offset, _ = tile_specs[spec_idx + 1]
            next_loaded = _adam_tile_load(ptrs, next_shape, next_ap, next_offset, amsgrad)
        front = _adam_tile_front(
            loaded,
            exp_avg_out,
            exp_avg_sq_out,
            max_exp_avg_sq_out,
            access_pattern,
            offset,
            _scalar_rows(inv_bc2_sqrt, parts),
            _scalar_rows(weight_decay, parts),
            beta1,
            beta2,
            eps,
            one_minus_beta1,
            one_minus_beta2,
            decoupled_wd,
            amsgrad,
        )
        if pending is not None:
            _adam_tile_back(*pending)
        pending = (
            front,
            param_out,
            access_pattern,
            offset,
            _scalar_rows(step_size, parts),
            _scalar_rows(weight_decay, parts),
            decoupled_wd,
        )
        loaded = next_loaded
    if pending is not None:
        _adam_tile_back(*pending)

    if amsgrad:
        return param_out, exp_avg_out, exp_avg_sq_out, max_exp_avg_sq_out
    return param_out, exp_avg_out, exp_avg_sq_out
