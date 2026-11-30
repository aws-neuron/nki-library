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

"""PyTorch reference for the SGD NKI kernel."""


def sgd_torch_ref(
    param_ptr,
    grad_ptr,
    momentum_buffer_ptr,
    lr_ptr,
    numel,
    weight_decay=0.0,
    momentum=0.0,
    dampening=0.0,
    nesterov=False,
    maximize=False,
    is_first_step=False,
):
    """Torch ref with signature matching sgd_kernel: one step of torch.optim._functional.sgd."""
    from torch.optim._functional import sgd

    # The functional API updates its arguments in place; work on copies so the inputs stay intact. It creates the
    # buffer (a copy of the step direction) when it is None.
    param = param_ptr.clone()
    buffers = [None if is_first_step or momentum == 0.0 else momentum_buffer_ptr.clone()]
    sgd(
        [param],
        [grad_ptr.clone()],
        buffers,
        weight_decay=weight_decay,
        momentum=momentum,
        lr=float(lr_ptr.reshape(-1)[0]),
        dampening=dampening,
        nesterov=nesterov,
        maximize=maximize,
    )
    result = {"param_out": param}
    if momentum != 0.0:
        result["momentum_buffer_out"] = buffers[0]
    return result
