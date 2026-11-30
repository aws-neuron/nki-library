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
This module implements a fused SGD optimizer kernel (momentum, dampening, Nesterov, weight decay).
"""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, get_verified_program_sharding_info


@nki.jit
def sgd_kernel(
    param_ptr: nl.NkiTensor,
    grad_ptr: nl.NkiTensor,
    momentum_buffer_ptr: nl.NkiTensor | None,
    lr_ptr: nl.NkiTensor,
    numel: int,
    weight_decay: float = 0.0,
    momentum: float = 0.0,
    dampening: float = 0.0,
    nesterov: bool = False,
    maximize: bool = False,
    is_first_step: bool = False,
):
    """
    SGD optimizer step for one parameter tensor in one pass over the parameter, gradient and momentum buffer.

    Computes the update of torch.optim.SGD, with optional momentum, dampening, Nesterov momentum, weight decay and
    maximize. As foreach ops, that update reads and writes the momentum buffer and the parameter once per op (three
    ops with momentum); this kernel reads each input once and writes each output once.
    TODO: Specify intended usage range (e.g., parameter count)

    Dimensions:
        N: Total number of elements in the parameter tensor (numel)
        ...: Any tensor shape containing N elements; all optimizer buffers share this shape
        P_MAX: Partition dimension size (128)

    Args:
        param_ptr (nl.NkiTensor): [...], Parameter tensor on HBM
        grad_ptr (nl.NkiTensor): [...], Gradient tensor on HBM
        momentum_buffer_ptr (nl.NkiTensor): [...], Momentum buffer on HBM. Not read when momentum is 0 or
            is_first_step is True, and None is accepted then
        lr_ptr (nl.NkiTensor): [P_MAX, 1], Learning rate, the same value in every partition, on HBM (FP32)
        numel (int): Number of elements in the parameter tensor
        weight_decay (float): L2 penalty coefficient (default: 0)
        momentum (float): Momentum factor (default: 0, no momentum buffer)
        dampening (float): Dampening for momentum (default: 0)
        nesterov (bool): If True, use Nesterov momentum; requires momentum > 0 and dampening 0 (default: False)
        maximize (bool): If True, maximize the objective instead of minimizing it (default: False)
        is_first_step (bool): If True, initialize the momentum buffer to the step direction instead of updating it,
            as torch.optim.SGD does for a parameter without a buffer (default: False)

    Returns:
        param_out (nl.NkiTensor): [...], Updated parameter tensor on HBM
        momentum_buffer_out (nl.NkiTensor): [...], Updated momentum buffer on HBM (only when momentum != 0)

    Notes:
        - The learning rate is a tensor so that learning-rate schedules reuse the compiled kernel; the other
          hyperparameters are compile-time constants.
        - FP32, BF16 and FP16 tensors; the parameter, gradient and momentum buffer share one dtype. The new momentum
          buffer is rounded to that dtype before the parameter update reads it. Intermediates that are not stored
          (weight-decayed gradient, Nesterov direction) are FP32.
        - The kernel runs as one program on one NeuronCore (LNC=1) and asserts that.

    Pseudocode:
        d = -grad if maximize else grad
        if weight_decay != 0:
            d = d + weight_decay * param
        if momentum != 0:
            buf = d if is_first_step else momentum * buf + (1 - dampening) * d
            d = d + momentum * buf if nesterov else buf
        param = param - lr * d
    """
    cfg = _SGDConfig(
        weight_decay=weight_decay,
        momentum=momentum,
        dampening=dampening,
        nesterov=nesterov,
        maximize=maximize,
        is_first_step=is_first_step,
    )
    _validate_sgd_inputs(param_ptr, grad_ptr, momentum_buffer_ptr, lr_ptr, numel, cfg)
    _, n_prgs, _ = get_verified_program_sharding_info("sgd_kernel", (0, 1))
    kernel_assert(n_prgs == 1, f"sgd_kernel runs as one program on one NeuronCore (LNC=1); got {n_prgs} programs")

    P_MAX = nl.tile_size.pmax
    use_momentum = momentum != 0.0
    param_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
    momentum_buffer_out = (
        nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm) if use_momentum else None
    )
    lr = nl.ndarray(lr_ptr.shape, dtype=lr_ptr.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=lr, src=lr_ptr)

    f_size = _F_SIZE_F32 if param_ptr.dtype == nl.float32 else _F_SIZE_16BIT
    if not use_momentum and weight_decay == 0.0:
        f_size *= _PLAIN_TILE_FACTOR
    tile_size = P_MAX * f_size
    n_aligned = (numel // P_MAX) * P_MAX
    num_tiles = div_ceil(n_aligned, tile_size)
    tail = numel - n_aligned

    for tile_idx in nl.affine_range(num_tiles):
        masked_f = min(f_size, (n_aligned - tile_idx * tile_size) // P_MAX)
        _sgd_tile_step(
            param_ptr,
            grad_ptr,
            momentum_buffer_ptr,
            param_out,
            momentum_buffer_out,
            shape=(P_MAX, masked_f),
            pattern=[[masked_f, P_MAX], [1, masked_f]],
            offset=tile_idx * tile_size,
            lr=lr,
            cfg=cfg,
        )
    if tail > 0:
        _sgd_tile_step(
            param_ptr,
            grad_ptr,
            momentum_buffer_ptr,
            param_out,
            momentum_buffer_out,
            shape=(tail, 1),
            pattern=[[1, tail], [1, 1]],
            offset=n_aligned,
            lr=lr[0:tail, 0:1],
            cfg=cfg,
        )

    if use_momentum:
        return param_out, momentum_buffer_out
    return param_out


# Free-dim elements per tile: each step holds the parameter, gradient and momentum buffer in their storage dtype
# plus up to two FP32 working tiles, so FP32 storage takes half the width of the 16-bit dtypes.
_F_SIZE_16BIT = 2048
_F_SIZE_F32 = 1024
# Without momentum and weight decay a step holds only the parameter, the gradient and the new parameter, and tiles twice
# as wide move the same bytes in fewer DMAs.
_PLAIN_TILE_FACTOR = 2


@dataclass(frozen=True)
class _SGDConfig:
    """Compile-time SGD hyperparameters."""

    weight_decay: float
    momentum: float
    dampening: float
    nesterov: bool
    maximize: bool
    is_first_step: bool


def _validate_sgd_inputs(
    param_ptr: nl.NkiTensor,
    grad_ptr: nl.NkiTensor,
    momentum_buffer_ptr: nl.NkiTensor | None,
    lr_ptr: nl.NkiTensor,
    numel: int,
    cfg: _SGDConfig,
) -> None:
    """Validate the public SGD input contract before tiling."""
    kernel_assert(numel > 0, f"numel must be positive, got {numel}")
    kernel_assert(param_ptr.size == numel, f"param_ptr size {param_ptr.size} must equal numel {numel}")
    kernel_assert(
        param_ptr.dtype == nl.float16 or param_ptr.dtype == nl.bfloat16 or param_ptr.dtype == nl.float32,
        f"param_ptr dtype must be float16, bfloat16, or float32, got {param_ptr.dtype}",
    )
    kernel_assert(grad_ptr.shape == param_ptr.shape, f"grad_ptr shape {grad_ptr.shape} must equal {param_ptr.shape}")
    kernel_assert(grad_ptr.dtype == param_ptr.dtype, f"grad_ptr dtype {grad_ptr.dtype} must equal {param_ptr.dtype}")
    if cfg.momentum != 0.0 and not cfg.is_first_step:
        kernel_assert(
            momentum_buffer_ptr is not None,
            "momentum_buffer_ptr is required when momentum != 0 and is_first_step is False",
        )
        kernel_assert(
            momentum_buffer_ptr.shape == param_ptr.shape,
            f"momentum_buffer_ptr shape {momentum_buffer_ptr.shape} must equal {param_ptr.shape}",
        )
        kernel_assert(
            momentum_buffer_ptr.dtype == param_ptr.dtype,
            f"momentum_buffer_ptr dtype {momentum_buffer_ptr.dtype} must equal {param_ptr.dtype}",
        )
    scalar_shape = (nl.tile_size.pmax, 1)
    kernel_assert(lr_ptr.shape == scalar_shape, f"lr_ptr shape {lr_ptr.shape} must equal {scalar_shape}")
    kernel_assert(lr_ptr.dtype == nl.float32, f"lr_ptr dtype must be float32, got {lr_ptr.dtype}")
    kernel_assert(cfg.momentum >= 0.0, f"momentum must be nonnegative, got {cfg.momentum}")
    kernel_assert(cfg.weight_decay >= 0.0, f"weight_decay must be nonnegative, got {cfg.weight_decay}")
    kernel_assert(
        not cfg.nesterov or (cfg.momentum > 0.0 and cfg.dampening == 0.0),
        f"nesterov requires momentum > 0 and dampening 0, got momentum {cfg.momentum}, dampening {cfg.dampening}",
    )


def _sgd_tile_step(
    param_ptr: nl.NkiTensor,
    grad_ptr: nl.NkiTensor,
    momentum_buffer_ptr: nl.NkiTensor | None,
    param_out: nl.NkiTensor,
    momentum_buffer_out: nl.NkiTensor | None,
    shape: tuple[int, int],
    pattern: list[list[int]],
    offset: int,
    lr: nl.NkiTensor,
    cfg: _SGDConfig,
) -> None:
    """
    Load one tile (shape [P, F] in SBUF; pattern and offset select its elements), apply the SGD update, store it.

    The momentum buffer tile is updated in place. The new parameter goes to a tile of its own: updated in place, the
    parameter tile would hold up the parameter load of the next tile until this tile's store has read it. The sign
    from maximize is carried to the instruction that consumes the gradient (subtract instead of add), so maximize adds
    an instruction only when the negated gradient is itself stored (first step without weight decay).
    """
    param = nl.ndarray(shape, dtype=param_ptr.dtype, buffer=nl.sbuf)
    grad = nl.ndarray(shape, dtype=grad_ptr.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=param, src=param_ptr.ap(pattern, offset))
    nisa.dma_copy(dst=grad, src=grad_ptr.ap(pattern, offset))

    # Step direction: d = sign * direction, sign -1 only for maximize without weight decay
    if cfg.weight_decay != 0.0:
        direction = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=direction,
            data=param,
            op0=nl.multiply,
            operand0=cfg.weight_decay,
            op1=nl.subtract if cfg.maximize else nl.add,
            operand1=grad,
        )
        sign = 1.0
    else:
        direction = grad
        sign = -1.0 if cfg.maximize else 1.0
    add_signed = nl.add if sign > 0.0 else nl.subtract

    update, update_sign = direction, sign
    if cfg.momentum != 0.0:
        if cfg.is_first_step and sign > 0.0 and cfg.weight_decay == 0.0:
            # buf = d = grad
            momentum_buf = grad
        elif cfg.is_first_step:
            # buf = d
            momentum_buf = nl.ndarray(shape, dtype=param_ptr.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=momentum_buf, data=direction, op0=nl.multiply, operand0=sign)
        else:
            # buf = momentum * buf + (1 - dampening) * d
            momentum_buf = nl.ndarray(shape, dtype=param_ptr.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=momentum_buf, src=momentum_buffer_ptr.ap(pattern, offset))
            scaled, add_scaled = direction, add_signed
            if cfg.dampening != 0.0:
                scaled = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=scaled,
                    data=direction,
                    op0=nl.multiply,
                    operand0=sign * (1.0 - cfg.dampening),
                    engine=nisa.scalar_engine,
                )
                add_scaled = nl.add
            nisa.scalar_tensor_tensor(
                dst=momentum_buf,
                data=momentum_buf,
                op0=nl.multiply,
                operand0=cfg.momentum,
                op1=add_scaled,
                operand1=scaled,
            )
        nisa.dma_copy(dst=momentum_buffer_out.ap(pattern, offset), src=momentum_buf)

        if cfg.nesterov:
            # d = d + momentum * buf
            update = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=update,
                data=momentum_buf,
                op0=nl.multiply,
                operand0=cfg.momentum,
                op1=add_signed,
                operand1=direction,
            )
        else:
            update = momentum_buf
        update_sign = 1.0

    # param = param - lr * d
    new_param = nl.ndarray(shape, dtype=param_ptr.dtype, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=new_param,
        data=update,
        op0=nl.multiply,
        operand0=lr,
        op1=nl.subtract if update_sign > 0.0 else nl.add,
        operand1=param,
        reverse1=update_sign > 0.0,
    )
    nisa.dma_copy(dst=param_out.ap(pattern, offset), src=new_param)
