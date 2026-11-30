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

"""PyTorch reference for the GLM5.3 MTP-layer prologue kernel.

Computes the whole contract -- mask, both norms, and the projection -- and nothing else. The
reference CONCATENATES where the kernel fuses, on purpose: ``concat(e, h) @ W`` is the definition,
and writing it that way here is what makes the kernel's split contraction a testable claim rather
than a restatement.

Staging precision is mirrored rather than computed in fp32 throughout. The kernel norms in fp32
(fp32 reduction, fp32 gamma) but writes the result back into the SAME bfloat16 tile it loaded, so
each norm rounds once; the projection then accumulates the whole ``2H`` contraction in one fp32
PSUM bank and rounds once on the drain. Those three roundings are the only ones, and they are
reproduced below.
"""

import torch


def _rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm in fp32: ``x * rsqrt(mean(x^2) + eps) * gamma``.

    Matches ``mla_proj_primitives.rmsnorm_inplace``, which reduces the squares in fp32 and folds
    the ``1 / F`` and the epsilon into the rsqrt activation's scale and bias.
    """
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * inv_rms * gamma


def mtp_prologue_torch_ref(
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    positions: torch.Tensor,
    enorm_weights: torch.Tensor,
    hnorm_weights: torch.Tensor,
    eh_proj_weights: torch.Tensor,
    eps: float = 1e-5,
    output_dtype=None,
) -> dict:
    """PyTorch reference for ``mtp_prologue.mtp_prologue``. Signature matches the kernel.

    Computation:
        e   = inputs_embeds * (positions != 0)
        e   = rmsnorm(e, enorm_weights, eps)
        h   = rmsnorm(previous_hidden, hnorm_weights, eps)
        out = concat(e, h) @ eh_proj_weights

    Dimensions:
        T: token slots
        H: hidden size

    Args:
        inputs_embeds: [T, H] embedding of each slot's draft token.
        previous_hidden: [T, H] previous model's post-final-norm hidden state, un-normed.
        positions: [T, 1] int32 absolute positions; only the ``== 0`` test is used.
        enorm_weights: [1, H] enorm gamma.
        hnorm_weights: [1, H] hnorm gamma.
        eh_proj_weights: [2H, H_out] projection weight, the checkpoint's [H, 2H] transposed and
            optionally COLUMN-SHARDED. ``H_out < H`` selects a slice of the output features; the
            matmul below needs no special case, which is the point -- column slicing commutes with
            the contraction, so each kept column is the same dot product it would be unsharded.
        eps: RMSNorm epsilon shared by both norms.
        output_dtype: output dtype; None means bfloat16.

    Returns:
        dict with "out": [T, H_out] this rank's slice of the MTP block's hidden_states input.
    """

    def _f32(t):
        return torch.as_tensor(t).to(torch.float32)

    T, H = inputs_embeds.shape

    # Cast to bfloat16 first: this is the precision the kernel reads out of HBM.
    embeds = _f32(inputs_embeds).to(torch.bfloat16).to(torch.float32)
    hidden = _f32(previous_hidden).to(torch.bfloat16).to(torch.float32)
    enorm_gamma = _f32(enorm_weights).reshape(1, H)
    hnorm_gamma = _f32(hnorm_weights).reshape(1, H)
    weight = _f32(eh_proj_weights)

    # A token at position 0 has no predecessor, so its embedding contributes nothing. Exact in any
    # dtype -- the multiplier is 1.0 or 0.0 -- so no rounding is introduced here.
    keep = (torch.as_tensor(positions).reshape(T, 1) != 0).to(torch.float32)
    embeds = embeds * keep

    # Each norm writes back into the kernel's bfloat16 staging tile, so each rounds exactly once.
    embeds = _rmsnorm(embeds, enorm_gamma, eps).to(torch.bfloat16).to(torch.float32)
    hidden = _rmsnorm(hidden, hnorm_gamma, eps).to(torch.bfloat16).to(torch.float32)

    # The definition. The kernel splits this into e @ weight[:H] + h @ weight[H:] accumulated in one
    # PSUM bank; keeping the concat here is what makes that split a claim the test can falsify.
    out = torch.cat([embeds, hidden], dim=-1) @ weight

    if output_dtype is None:
        output_dtype = torch.bfloat16
    elif isinstance(output_dtype, str):
        output_dtype = getattr(torch, output_dtype)

    # The kernel drains PSUM into an output-dtype SBUF tile before the HBM store, so the result is
    # rounded to bfloat16 even when output_dtype is wider.
    return {"out": out.to(torch.bfloat16).to(output_dtype)}
