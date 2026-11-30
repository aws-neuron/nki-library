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

"""PyTorch reference for the GLM5.3 MTP greedy sampling tail.

The reference deliberately does NOT reproduce the kernel's two-``all_reduce`` trick. It
ALL-GATHERS every rank's logit shard, concatenates them into the full ``[T, V]`` row, and takes a
plain ``torch.argmax`` -- the definition. That is the whole point of writing it this way: the
complement-key reduce is the kernel's claim, and a reference that re-implemented it could only
confirm the code agrees with itself. Concatenating in group order also independently pins the
``vocab_base`` arithmetic, which is the one rank-variant input and the easiest thing to get wrong.
"""

import numpy as np
import torch

from ...experimental.collectives.distributed_adapter import get_pg


def _rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm in fp32, matching the kernel's fp32 reduction and fp32 gamma."""
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * inv_rms * gamma


def glm53_mtp_greedy_tail_torch_ref(
    hidden_states: np.ndarray,
    gamma: np.ndarray,
    lm_head_weight_t: np.ndarray,
    vocab_base: np.ndarray,
    vocab_replica_group,
    vocab_size: int,
    eps: float = 1e-5,
    emit_logits: bool = False,
) -> dict:
    """Reference matching ``glm53_mtp_greedy_tail``. Signature matches the kernel.

    Computation:
        x      = rmsnorm(hidden_states, gamma, eps)
        logits = x @ lm_head_weight_t                    # [T, V_s], this rank's shard
        full   = all_gather(logits) concatenated in group order      # [T, V]
        token  = argmax(full, dim=-1)                                # ties -> lowest id

    Dimensions:
        T: rows needing a token (one per sequence)
        H: hidden size
        V_s: this rank's vocab shard
        V: global vocab

    Args:
        hidden_states: [T, H] replicated hidden states.
        gamma: [1, H] final RMSNorm weight.
        lm_head_weight_t: [H, V_s] transposed bf16 vocab shard.
        vocab_base: [1, 1] int32 this rank's ``rank * V_s``.
        vocab_replica_group: the ReplicaGroup naming every rank that shares the vocab.
        vocab_size: V.
        eps: RMSNorm epsilon.
        emit_logits: also return this rank's [T, V_s] fp32 logit shard.

    Returns:
        dict with "tokens": [T, 1] uint32, plus "logits" when ``emit_logits``.
    """
    pg = get_pg(vocab_replica_group)

    def _f32(t):
        # Cast in NUMPY, not torch: the collective framework hands the reference raw kernel inputs,
        # so a bf16 array arrives as ml_dtypes.bfloat16, which torch.as_tensor rejects outright.
        return torch.from_numpy(np.asarray(t, dtype=np.float32))

    hidden = _f32(hidden_states)
    T, H = hidden.shape
    v_s = np.asarray(lm_head_weight_t).shape[1]

    # bf16 is what the kernel reads out of HBM for the activations and the weight alike.
    x = hidden.to(torch.bfloat16).to(torch.float32)
    gamma_f = _f32(gamma).reshape(1, H)
    weight = _f32(lm_head_weight_t)

    # The kernel's bf16 boundary: (x * gamma) is rounded to bf16 by the transpose that feeds the
    # GEMM, and the per-row rms is applied afterwards on the PSUM read (deferred, exact algebra).
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    scaled = (x * gamma_f).to(torch.bfloat16).to(torch.float32)
    logits = (scaled @ weight) * inv_rms

    # Concatenate every rank's shard in GROUP ORDER, so column j of the assembled row is global
    # vocab id j. This is what makes the reference an independent check of vocab_base.
    world = torch.distributed.get_world_size(group=pg)
    gathered = [torch.zeros_like(logits) for _ in range(world)]
    torch.distributed.all_gather(gathered, logits.contiguous(), group=pg)
    full = torch.cat(gathered, dim=-1)

    base = int(np.asarray(vocab_base).reshape(-1)[0])
    if full.shape[-1] != vocab_size:
        raise ValueError(f"gathered vocab {full.shape[-1]} != vocab_size {vocab_size}")
    if base % v_s:
        raise ValueError(f"vocab_base {base} is not a multiple of the shard width {v_s}")

    # torch.argmax returns the FIRST maximum, which is the rule the kernel's complement key
    # reproduces across ranks and nc_find_index8 reproduces within a shard.
    tokens = torch.argmax(full, dim=-1).reshape(T, 1).to(torch.int64)

    # In the kernel's output order, which is the order the test harness names the outputs in.
    out_tokens = tokens.numpy().astype(np.uint32)
    if emit_logits:
        return {"logits": logits.numpy().astype(np.float32), "tokens": out_tokens}
    return {"tokens": out_tokens}
