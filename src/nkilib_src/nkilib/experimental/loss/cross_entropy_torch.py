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

"""PyTorch reference implementation for cross entropy loss kernel.

The reference mirrors the kernel's numerics rather than calling F.cross_entropy: it excludes
the target logit from the log-sum-exp and forms the loss and the target gradient from the
resulting margin, so it stays exact (in float64) when the target dominates. F.cross_entropy
computes lse - z_t and exp(z_t - lse) - 1, which round to exactly 0 once the margin exceeds
~16.6 in float32 (~36.7 in float64), and would hide that failure in the kernel.
"""

import torch
import torch.nn.functional as F

# Rows of logits converted to float64 at a time. Each row is independent, so working on slices of rows
# gives the same values while keeping the float64 copies to a slice: a whole [N, V] copy of the largest
# sweep shapes (e.g. 10,240 x 201,088) is about 16 GB, and the log-sum-exp needs several.
_ROWS_PER_SLICE = 1024


def _target_excluded_lse(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (z_t, logsumexp over j != t) in float64 for logits [N, V] and targets [N]."""
    logits = logits.detach()
    t = targets.long().view(-1, 1)
    num_rows = logits.shape[0]
    z_t = torch.empty(num_rows, dtype=torch.float64, device=logits.device)
    lse_excl = torch.empty(num_rows, dtype=torch.float64, device=logits.device)
    for start in range(0, num_rows, _ROWS_PER_SLICE):
        rows = slice(start, start + _ROWS_PER_SLICE)
        z = logits[rows].to(torch.float64, copy=True)
        z_t[rows] = z.gather(1, t[rows]).squeeze(1)
        z.scatter_(1, t[rows], float("-inf"))
        lse_excl[rows] = torch.logsumexp(z, dim=1)
    return z_t, lse_excl


def cross_entropy_forward_torch_ref(
    logits_hbm: torch.Tensor,
    targets_hbm: torch.Tensor,
    positions_per_batch: int = 32,
    chunk_size: int = 32768,
    dtype=None,
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference implementation of cross entropy forward pass.

    Args:
        logits_hbm: Input logits tensor of shape [num_positions, vocab_size]
        targets_hbm: Target indices tensor of shape [num_positions]
        positions_per_batch: Hardware param (ignored, included for signature matching)
        chunk_size: Hardware param (ignored, included for signature matching)
        dtype: Hardware param (ignored, included for signature matching)

    Returns:
        dict with keys:
            loss_hbm: Cross entropy loss per position [num_positions], in logits dtype
            lse_state_hbm: [num_positions, 2] float32: column 0 the log-sum-exp over all logits, column 1 the
                margin z_t - lse over the non-target logits
    """
    z_t, lse_excl = _target_excluded_lse(logits_hbm, targets_hbm)
    margin = z_t - lse_excl
    # loss = log(1 + exp(-margin)) = lse_full - z_t, without the cancellation of the right-hand side.
    loss = F.softplus(-margin)
    lse_full = torch.maximum(z_t, lse_excl) + F.softplus(-margin.abs())
    return {"loss_hbm": loss.to(logits_hbm.dtype), "lse_state_hbm": torch.stack([lse_full, margin], dim=1).float()}


def cross_entropy_backward_torch_ref(
    logits_hbm: torch.Tensor,
    targets_hbm: torch.Tensor,
    lse_state_hbm: torch.Tensor = None,
    reduction: str = "mean",
    positions_per_batch: int = 32,
    chunk_size: int = 32768,
    dtype=None,
    inplace: bool = True,
) -> dict[str, torch.Tensor]:
    """
    PyTorch reference implementation of cross entropy backward pass.

    Args:
        logits_hbm: Input logits tensor of shape [num_positions, vocab_size]
        targets_hbm: Target indices tensor of shape [num_positions]
        lse_state_hbm: LSE state from forward pass (ignored, recomputed here)
        reduction: 'mean' or 'sum'
        positions_per_batch: Hardware param (ignored, included for signature matching)
        chunk_size: Hardware param (ignored, included for signature matching)
        dtype: Hardware param (ignored, included for signature matching)
        inplace: Hardware param (ignored, included for signature matching)

    Returns:
        dict with keys:
            grad_logits_hbm: Gradient with respect to logits [num_positions, vocab_size]
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unknown reduction: {reduction}. Use 'mean' or 'sum'.")

    num_positions = logits_hbm.shape[0]
    grad_scale = 1.0 / num_positions if reduction == "mean" else 1.0

    z_t, lse_excl = _target_excluded_lse(logits_hbm, targets_hbm)
    margin = z_t - lse_excl
    lse_full = torch.maximum(z_t, lse_excl) + F.softplus(-margin.abs())
    # Target gradient is -(1 - q_t) = -sigmoid(-margin), formed without subtracting from 1.
    grad_t = (-grad_scale * torch.sigmoid(-margin)).view(-1, 1)
    t = targets_hbm.long().view(-1, 1)
    logits = logits_hbm.detach()
    grad_logits = torch.empty_like(logits)
    for start in range(0, logits.shape[0], _ROWS_PER_SLICE):
        rows = slice(start, start + _ROWS_PER_SLICE)
        grad = torch.exp(logits[rows].double() - lse_full[rows].view(-1, 1)) * grad_scale
        grad.scatter_(1, t[rows], grad_t[rows])
        grad_logits[rows] = grad.to(logits.dtype)
    return {"logits_hbm": grad_logits}
