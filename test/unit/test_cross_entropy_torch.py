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
"""Pin the cross-entropy torch references to PyTorch's own cross entropy in float64.

The references avoid the ``lse - z_t`` / ``exp(z_t - lse) - 1`` forms because those collapse to 0 once the
target leads the other logits by more than ~5.5 (bf16), ~16.6 (fp32) or ~36.7 (fp64). Below the fp64 cliff
``F.cross_entropy`` and its autograd gradient are exact, so they certify the references' formulas there.
"""

import pytest
import torch
import torch.nn.functional as F
from nkilib_src.nkilib.experimental.loss.cross_entropy_torch import (
    cross_entropy_backward_torch_ref,
    cross_entropy_forward_torch_ref,
)

# Target-logit margins over the log-sum-exp of the other logits. 20 is far past the bf16 and fp32 cliffs
# while F.cross_entropy in float64 is still accurate to ulp(lse) / e^-20, about 2e-6 relative for lse ~ 30.
MARGINS = (-8.0, -1.0, 0.0, 2.5, 6.0, 12.0, 20.0)
NUM_POSITIONS = 64
VOCAB = 1000


def _margin_logits(generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """float64 logits whose row i has target margin MARGINS[i % len(MARGINS)] over random non-target logits."""
    z = torch.randn(NUM_POSITIONS, VOCAB, dtype=torch.float64, generator=generator)
    targets = torch.randint(0, VOCAB, (NUM_POSITIONS,), generator=generator)
    rows = torch.arange(NUM_POSITIONS)
    z[rows, targets] = float("-inf")
    lse_others = torch.logsumexp(z, dim=1)
    margins = torch.tensor([MARGINS[i % len(MARGINS)] for i in range(NUM_POSITIONS)], dtype=torch.float64)
    z[rows, targets] = lse_others + margins
    return z, targets


def _random_logits(generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    z = 3.0 * torch.randn(NUM_POSITIONS, VOCAB, dtype=torch.float64, generator=generator)
    targets = torch.randint(0, VOCAB, (NUM_POSITIONS,), generator=generator)
    return z, targets


@pytest.mark.parametrize("make_logits", [_margin_logits, _random_logits], ids=["margins", "random"])
def test_forward_matches_torch_cross_entropy_in_fp64(make_logits):
    z, targets = make_logits(torch.Generator().manual_seed(0))
    out = cross_entropy_forward_torch_ref(z, targets)
    loss, state = out["loss_hbm"].double(), out["lse_state_hbm"].double()

    torch.testing.assert_close(loss, F.cross_entropy(z, targets, reduction="none"), rtol=1e-5, atol=0.0)
    # The state is float32 like the kernel's, so its columns carry 2^-24 relative rounding.
    # Column 0 is the full log-sum-exp.
    torch.testing.assert_close(state[:, 0], torch.logsumexp(z, dim=1), rtol=1e-6, atol=0.0)
    # Column 1 is the margin z_t - lse over the other logits; the counterpart removes the target's exponential.
    z_t = z[torch.arange(NUM_POSITIONS), targets]
    lse_others = torch.log(torch.exp(z).sum(dim=1) - torch.exp(z_t))
    # atol covers the margin-0 rows, where the counterpart's roundoff (~1e-15) has no relative scale.
    torch.testing.assert_close(state[:, 1], z_t - lse_others, rtol=1e-6, atol=1e-6)
    # loss == softplus(-margin) ties the margin column to the loss without the lse - z_t cancellation.
    torch.testing.assert_close(loss, F.softplus(-state[:, 1]), rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("make_logits", [_margin_logits, _random_logits], ids=["margins", "random"])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_backward_matches_torch_autograd_in_fp64(make_logits, reduction):
    z, targets = make_logits(torch.Generator().manual_seed(1))
    grad = cross_entropy_backward_torch_ref(z, targets, reduction=reduction)["logits_hbm"].double()

    z_leaf = z.clone().requires_grad_(True)
    F.cross_entropy(z_leaf, targets, reduction=reduction).backward()
    torch.testing.assert_close(grad, z_leaf.grad, rtol=1e-6, atol=0.0)
    # Softmax gradients sum to zero per position; a collapsed target entry would leave e^-m behind.
    torch.testing.assert_close(grad.sum(dim=1), torch.zeros(NUM_POSITIONS, dtype=torch.float64), rtol=0.0, atol=1e-13)


def test_references_stay_exact_past_the_fp64_cliff():
    """Where F.cross_entropy itself rounds to 0, the references still return the closed forms."""
    margin = 40.0
    z = torch.zeros(1, 3, dtype=torch.float64)
    z[0, 0] = margin + torch.log(torch.tensor(2.0, dtype=torch.float64))  # two non-target logits at 0
    targets = torch.zeros(1, dtype=torch.long)
    assert F.cross_entropy(z, targets, reduction="none").item() == 0.0

    loss = cross_entropy_forward_torch_ref(z, targets)["loss_hbm"].double()
    grad = cross_entropy_backward_torch_ref(z, targets, reduction="sum")["logits_hbm"].double()
    expected = torch.exp(torch.tensor(-margin, dtype=torch.float64))
    torch.testing.assert_close(loss[0], expected, rtol=1e-9, atol=0.0)
    torch.testing.assert_close(grad[0, 0], -expected, rtol=1e-9, atol=0.0)
    torch.testing.assert_close(
        grad[0].sum(), torch.zeros((), dtype=torch.float64), rtol=0.0, atol=1e-12 * expected.item()
    )
