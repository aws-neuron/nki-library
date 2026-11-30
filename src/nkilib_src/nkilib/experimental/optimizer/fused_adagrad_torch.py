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

"""PyTorch reference for the Adagrad NKI kernel."""

import torch


def adagrad_torch_ref(
    param_ptr,
    grad_ptr,
    state_sum_ptr,
    clr_ptr,
    numel,
    eps=1e-10,
    weight_decay=0.0,
    maximize=False,
):
    """Torch ref with signature matching adagrad_kernel: one step of torch.optim._functional.adagrad.

    The kernel takes the step learning rate clr = lr / (1 + (step - 1) * lr_decay); the functional API recomputes it
    from lr, lr_decay and the step counter, so it is called with lr = clr and lr_decay = 0.
    """
    from torch.optim._functional import adagrad

    # The functional API updates its arguments in place; work on copies so the inputs stay intact.
    param, state_sum = param_ptr.clone(), state_sum_ptr.clone()
    adagrad(
        [param],
        [grad_ptr.clone()],
        [state_sum],
        [torch.tensor(0.0)],
        lr=float(clr_ptr.reshape(-1)[0]),
        weight_decay=weight_decay,
        lr_decay=0.0,
        eps=eps,
        maximize=maximize,
    )
    return {"param_out": param, "state_sum_out": state_sum}
