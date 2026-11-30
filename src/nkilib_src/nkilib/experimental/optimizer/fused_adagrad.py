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
This module implements a fused Adagrad optimizer kernel (weight decay, learning-rate decay).
"""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, get_verified_program_sharding_info


@nki.jit
def adagrad_kernel(
    param_ptr: nl.NkiTensor,
    grad_ptr: nl.NkiTensor,
    state_sum_ptr: nl.NkiTensor,
    clr_ptr: nl.NkiTensor,
    numel: int,
    eps: float = 1e-10,
    weight_decay: float = 0.0,
    maximize: bool = False,
):
    """
    Adagrad optimizer step for one parameter tensor in one pass over the parameter, gradient and squared-gradient sum.

    Computes the update of torch.optim.Adagrad, with optional weight decay and maximize. As foreach ops, that update
    takes five ops (accumulate, square root, add epsilon, scale, divide), each reading and writing whole tensors; this
    kernel reads each input once and writes each output once.
    TODO: Specify intended usage range (e.g., parameter count)

    Dimensions:
        N: Total number of elements in the parameter tensor (numel)
        ...: Any tensor shape containing N elements; all optimizer buffers share this shape
        P_MAX: Partition dimension size (128)

    Args:
        param_ptr (nl.NkiTensor): [...], Parameter tensor on HBM
        grad_ptr (nl.NkiTensor): [...], Gradient tensor on HBM
        state_sum_ptr (nl.NkiTensor): [...], Running sum of squared gradients on HBM
        clr_ptr (nl.NkiTensor): [P_MAX, 1], Learning rate of this step, lr / (1 + (step - 1) * lr_decay) with step
            counted from 1, the same value in every partition, on HBM (FP32)
        numel (int): Number of elements in the parameter tensor
        eps (float): Term added to the denominator for numerical stability (default: 1e-10)
        weight_decay (float): L2 penalty coefficient (default: 0)
        maximize (bool): If True, maximize the objective instead of minimizing it (default: False)

    Returns:
        param_out (nl.NkiTensor): [...], Updated parameter tensor on HBM
        state_sum_out (nl.NkiTensor): [...], Updated sum of squared gradients on HBM

    Notes:
        - The step learning rate is a tensor so that learning-rate decay and schedules reuse the compiled kernel;
          eps, weight_decay and maximize are compile-time constants.
        - FP32, BF16 and FP16 tensors; the parameter, gradient and squared-gradient sum share one dtype. The new sum
          is rounded to that dtype before the square root reads it. Intermediates that are not stored are FP32.
        - The kernel runs as one program on one NeuronCore (LNC=1) and asserts that.
        - Tiles hold 4096 (16-bit) or 2048 (FP32) elements per partition, or half that when the tensor has fewer
          than four such tiles, so that small tensors still have tiles to overlap.
        - Each tile goes through three compute stages: the square of the gradient (Scalar Engine); the new
          squared-gradient sum (Vector Engine), its store and 1 / (sqrt(state_sum) + eps) (Scalar Engine); the
          parameter update (Vector Engine) and its store. The tile loop is unrolled at trace time: step s loads tile
          s, squares tile s - 1, sums tile s - 2 and updates tile s - 3. With three tiles or more it runs in program
          order, so each engine's next instruction belongs to a tile whose inputs are ready, and the tile DMAs use
          hardware descriptor generation; with one or two tiles the compiler orders the instructions and the
          GpSimd Engine generates the descriptors, which is faster when there is little to overlap.

    Pseudocode:
        def square(tile):
            g = -grad if maximize else grad
            if weight_decay != 0:
                g = g + weight_decay * param
            work = g * g

        def sum(tile):
            state_sum = state_sum + work
            store(state_sum)
            inv_std = 1 / (sqrt(state_sum) + eps)

        def update(tile):
            param = param - clr * g * inv_std
            store(param)

        # Full tiles, then the tail as one [tail, 1] tile
        for s in range(num_tiles + 3):
            load(tile s)
            square(tile s - 1)
            sum(tile s - 2)
            update(tile s - 3)
    """
    cfg = _AdagradConfig(eps=eps, weight_decay=weight_decay, maximize=maximize)
    _validate_adagrad_inputs(param_ptr, grad_ptr, state_sum_ptr, clr_ptr, numel, cfg)
    _, n_prgs, _ = get_verified_program_sharding_info("adagrad_kernel", (0, 1))
    kernel_assert(n_prgs == 1, f"adagrad_kernel runs as one program on one NeuronCore (LNC=1); got {n_prgs} programs")

    P_MAX = nl.tile_size.pmax
    param_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
    state_sum_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
    clr = nl.ndarray(clr_ptr.shape, dtype=clr_ptr.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=clr, src=clr_ptr)

    wide_f_size = _F_SIZE_F32 if param_ptr.dtype == nl.float32 else _F_SIZE_16BIT
    n_aligned = (numel // P_MAX) * P_MAX
    f_size = wide_f_size if n_aligned >= _MIN_WIDE_TILES * P_MAX * wide_f_size else wide_f_size // 2
    tile_size = P_MAX * f_size
    num_tiles = div_ceil(n_aligned, tile_size)
    tail = numel - n_aligned

    # (shape, access pattern, HBM offset, partitions) of each tile: full tiles, then the tail
    tile_specs = []
    for tile_idx in range(num_tiles):
        masked_f = min(f_size, (n_aligned - tile_idx * tile_size) // P_MAX)
        tile_specs.append(((P_MAX, masked_f), [[masked_f, P_MAX], [1, masked_f]], tile_idx * tile_size, P_MAX))
    if tail > 0:
        tile_specs.append(((tail, 1), [[1, tail], [1, 1]], n_aligned, tail))

    # Program order keeps the pipeline: the scheduler would otherwise move each tile's update next to its sum, and the
    # Vector Engine would wait for that tile's square root and reciprocal
    ptrs = (param_ptr, grad_ptr, state_sum_ptr)
    outs = (param_out, state_sum_out)
    if num_tiles >= _MIN_PIPELINED_TILES:
        with nl.no_reorder():
            _adagrad_tile_loop(tile_specs, ptrs, outs, clr, cfg, dge_mode=nisa.dge_mode.hwdge)
    else:
        _adagrad_tile_loop(tile_specs, ptrs, outs, clr, cfg, dge_mode=nisa.dge_mode.swdge)
    return param_out, state_sum_out


# Free-dim elements per tile. The pipelined tile loop keeps four tiles in SBUF, one per stage: the loaded parameter,
# gradient and squared-gradient sum in their storage dtype, an FP32 working tile from the square on, and with weight
# decay an FP32 gradient; FP32 storage takes half the width of the 16-bit dtypes.
_F_SIZE_16BIT = 4096
_F_SIZE_F32 = 2048
# Tensors with fewer full tiles of that width use half-width tiles (on trn2, two wide tiles ran slower than four
# half-width ones, and four wide tiles faster than eight half-width ones)
_MIN_WIDE_TILES = 4
# Tensors with fewer tiles keep the compiler's instruction order and software-DGE tile DMAs
_MIN_PIPELINED_TILES = 3


@dataclass(frozen=True)
class _AdagradConfig:
    """Compile-time Adagrad hyperparameters."""

    eps: float
    weight_decay: float
    maximize: bool


def _validate_adagrad_inputs(
    param_ptr: nl.NkiTensor,
    grad_ptr: nl.NkiTensor,
    state_sum_ptr: nl.NkiTensor,
    clr_ptr: nl.NkiTensor,
    numel: int,
    cfg: _AdagradConfig,
) -> None:
    """Validate the public Adagrad input contract before tiling."""
    kernel_assert(numel > 0, f"numel must be positive, got {numel}")
    kernel_assert(param_ptr.size == numel, f"param_ptr size {param_ptr.size} must equal numel {numel}")
    kernel_assert(
        param_ptr.dtype == nl.float16 or param_ptr.dtype == nl.bfloat16 or param_ptr.dtype == nl.float32,
        f"param_ptr dtype must be float16, bfloat16, or float32, got {param_ptr.dtype}",
    )
    kernel_assert(grad_ptr.shape == param_ptr.shape, f"grad_ptr shape {grad_ptr.shape} must equal {param_ptr.shape}")
    kernel_assert(grad_ptr.dtype == param_ptr.dtype, f"grad_ptr dtype {grad_ptr.dtype} must equal {param_ptr.dtype}")
    kernel_assert(
        state_sum_ptr.shape == param_ptr.shape,
        f"state_sum_ptr shape {state_sum_ptr.shape} must equal {param_ptr.shape}",
    )
    kernel_assert(
        state_sum_ptr.dtype == param_ptr.dtype,
        f"state_sum_ptr dtype {state_sum_ptr.dtype} must equal {param_ptr.dtype}",
    )
    scalar_shape = (nl.tile_size.pmax, 1)
    kernel_assert(clr_ptr.shape == scalar_shape, f"clr_ptr shape {clr_ptr.shape} must equal {scalar_shape}")
    kernel_assert(clr_ptr.dtype == nl.float32, f"clr_ptr dtype must be float32, got {clr_ptr.dtype}")
    kernel_assert(cfg.eps >= 0.0, f"eps must be nonnegative, got {cfg.eps}")
    kernel_assert(cfg.weight_decay >= 0.0, f"weight_decay must be nonnegative, got {cfg.weight_decay}")


def _adagrad_tile_loop(
    tile_specs: list,
    ptrs: tuple,
    outs: tuple,
    clr: nl.NkiTensor,
    cfg: _AdagradConfig,
    dge_mode: nisa.dge_mode,
) -> None:
    """
    Software-pipelined tile loop, unrolled at trace time: step s loads tile s, squares tile s - 1, sums tile s - 2
    and updates the parameter of tile s - 3.

    Args:
        tile_specs (list): (shape, HBM access pattern, HBM offset, partitions) of each tile, in order
        ptrs (tuple): param_ptr, grad_ptr and state_sum_ptr on HBM
        outs (tuple): param_out and state_sum_out on HBM
        clr (nl.NkiTensor): [P_MAX, 1], Learning rate of this step in SBUF (FP32)
        cfg (_AdagradConfig): Compile-time Adagrad hyperparameters
        dge_mode (nisa.dge_mode): Descriptor generation mode of the tile DMAs
    """
    param_out, state_sum_out = outs
    num_specs = len(tile_specs)
    loaded, squared, summed = {}, {}, {}
    for step in range(num_specs + 3):
        if step < num_specs:
            shape, pattern, offset, _ = tile_specs[step]
            loaded[step] = _adagrad_tile_load(ptrs=ptrs, shape=shape, pattern=pattern, offset=offset, dge_mode=dge_mode)
        if 0 <= step - 1 < num_specs:
            squared[step - 1] = _adagrad_tile_square(tiles=loaded.pop(step - 1), cfg=cfg)
        if 0 <= step - 2 < num_specs:
            _, pattern, offset, _ = tile_specs[step - 2]
            summed[step - 2] = _adagrad_tile_sum(
                squared=squared.pop(step - 2),
                state_sum_out=state_sum_out,
                pattern=pattern,
                offset=offset,
                cfg=cfg,
                dge_mode=dge_mode,
            )
        if 0 <= step - 3 < num_specs:
            _, pattern, offset, parts = tile_specs[step - 3]
            _adagrad_tile_update(
                summed=summed.pop(step - 3),
                param_out=param_out,
                pattern=pattern,
                offset=offset,
                clr=clr if parts == nl.tile_size.pmax else clr[0:parts, 0:1],
                dge_mode=dge_mode,
            )


def _adagrad_tile_load(
    ptrs: tuple,
    shape: tuple[int, int],
    pattern: list[list[int]],
    offset: int,
    dge_mode: nisa.dge_mode,
) -> list[nl.NkiTensor]:
    """
    Load one tile of the parameter, gradient and squared-gradient sum from HBM into SBUF, in their storage dtype.

    Args:
        ptrs (tuple): param_ptr, grad_ptr and state_sum_ptr on HBM
        shape (tuple[int, int]): SBUF tile shape [P, F]
        pattern (list[list[int]]): HBM access pattern of the tile
        offset (int): HBM element offset of the tile
        dge_mode (nisa.dge_mode): Descriptor generation mode of the DMAs

    Returns:
        list[nl.NkiTensor]: param, grad and state_sum SBUF tiles
    """
    tiles = []
    for ptr in ptrs:
        tile = nl.ndarray(shape, dtype=ptr.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=ptr.ap(pattern, offset), dge_mode=dge_mode)
        tiles.append(tile)
    return tiles


def _adagrad_tile_square(tiles: list[nl.NkiTensor], cfg: _AdagradConfig) -> tuple:
    """
    First stage of one tile's update: the gradient g (with weight decay) and its square on the Scalar Engine.

    Without weight decay the sign from maximize is carried to the parameter update (add instead of subtract): the
    square does not depend on it.

    Args:
        tiles (list[nl.NkiTensor]): param, grad and state_sum SBUF tiles from _adagrad_tile_load
        cfg (_AdagradConfig): Compile-time Adagrad hyperparameters

    Returns:
        tuple: param, the gradient g, state_sum, g * g (FP32) and the sign of the parameter update, for
            _adagrad_tile_sum
    """
    param, grad, state_sum = tiles
    shape = param.shape

    # Gradient g = sign * gradient, sign -1 only for maximize without weight decay
    if cfg.weight_decay != 0.0:
        gradient = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=gradient,
            data=param,
            op0=nl.multiply,
            operand0=cfg.weight_decay,
            op1=nl.subtract if cfg.maximize else nl.add,
            operand1=grad,
        )
        sign = 1.0
    else:
        gradient = grad
        sign = -1.0 if cfg.maximize else 1.0

    work = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=work, op=nl.square, data=gradient)
    return param, gradient, state_sum, work, sign


def _adagrad_tile_sum(
    squared: tuple,
    state_sum_out: nl.NkiTensor,
    pattern: list[list[int]],
    offset: int,
    cfg: _AdagradConfig,
    dge_mode: nisa.dge_mode,
) -> tuple:
    """
    Second stage of one tile's update: state_sum = state_sum + g * g, its store, and 1 / (sqrt(state_sum) + eps).

    The squared-gradient sum tile is updated in place, and 1 / (sqrt(state_sum) + eps) goes to the square's tile,
    which the sum has read: the square root waits for the sum anyway.

    Args:
        squared (tuple): param, g, state_sum, g * g and the sign of the update from _adagrad_tile_square
        state_sum_out (nl.NkiTensor): [...], Output sum of squared gradients on HBM
        pattern (list[list[int]]): HBM access pattern of the tile
        offset (int): HBM element offset of the tile
        cfg (_AdagradConfig): Compile-time Adagrad hyperparameters
        dge_mode (nisa.dge_mode): Descriptor generation mode of the store

    Returns:
        tuple: param, g, inv_std (FP32) and the sign of the parameter update, for _adagrad_tile_update
    """
    param, gradient, state_sum, work, sign = squared
    nisa.tensor_tensor(dst=state_sum, data1=state_sum, data2=work, op=nl.add)
    nisa.dma_copy(dst=state_sum_out.ap(pattern, offset), src=state_sum, dge_mode=dge_mode)
    nisa.activation(dst=work, op=nl.sqrt, data=state_sum)
    nisa.activation(dst=work, op=nl.reciprocal, data=work, bias=cfg.eps)
    return param, gradient, work, sign


def _adagrad_tile_update(
    summed: tuple,
    param_out: nl.NkiTensor,
    pattern: list[list[int]],
    offset: int,
    clr: nl.NkiTensor,
    dge_mode: nisa.dge_mode,
) -> None:
    """
    Last stage of one tile's update: param = param - clr * g * inv_std, and its store.

    Args:
        summed (tuple): param, g, inv_std and the sign of the update from _adagrad_tile_sum
        param_out (nl.NkiTensor): [...], Output parameter tensor on HBM
        pattern (list[list[int]]): HBM access pattern of the tile
        offset (int): HBM element offset of the tile
        clr (nl.NkiTensor): [tile partitions, 1], Learning rate of this step in SBUF (FP32)
        dge_mode (nisa.dge_mode): Descriptor generation mode of the store
    """
    param, gradient, inv_std, sign = summed
    # step = (g * clr) * inv_std, into inv_std's tile
    nisa.scalar_tensor_tensor(
        dst=inv_std, data=gradient, op0=nl.multiply, operand0=clr, op1=nl.multiply, operand1=inv_std
    )
    nisa.tensor_tensor(dst=param, data1=param, data2=inv_std, op=nl.subtract if sign > 0.0 else nl.add)
    nisa.dma_copy(dst=param_out.ap(pattern, offset), src=param, dge_mode=dge_mode)
