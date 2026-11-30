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
interpolate_neuron forward and backward (input and bias gradients, through the fused epilogue) on one trn2
NeuronCore against float64 CPU autograd; needs torch-neuronx, not collected by pytest.

    python interpolate_neuron_check.py LNC     # prints one line per call and exits 1 on any failure
"""

import importlib
import sys
from typing import Any

# (input shape, F.interpolate keyword arguments, out_scale, per-channel bias, activation): every activation, the
# polyphase, banded and small-plane paths, antialias, lanczos and 5-D input
CASES: list[tuple[tuple[int, ...], dict[str, Any], float, bool, str]] = [
    ((2, 6, 17, 23), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}, 1.0, False, "none"),
    ((2, 6, 17, 23), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}, 0.5, True, "relu"),
    ((1, 8, 37, 50), {"size": (100, 133), "mode": "bilinear", "align_corners": False}, 1.5, True, "silu"),
    ((1, 64, 8, 8), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}, 1.0, True, "gelu"),
    ((2, 5, 12, 20), {"scale_factor": 2.0, "mode": "nearest"}, -1.0, True, "sigmoid"),
    (
        (1, 3, 64, 96),
        {"scale_factor": 0.5, "mode": "bilinear", "align_corners": False, "antialias": True},
        2.0,
        False,
        "tanh",
    ),
    ((1, 2, 4, 6, 8), {"scale_factor": 2.0, "mode": "trilinear", "align_corners": False}, 1.0, False, "none"),
    ((1, 3, 64, 96), {"scale_factor": 0.5, "mode": "lanczos", "antialias": True}, 1.0, True, "relu"),
]


def _errors(got, ref, ref32) -> tuple[float, float, float]:
    """(max |got - ref|, torch's own fp32 error, the bar: twice that, or 1e-5 of max(1, max |ref|))."""
    ref = ref.detach()
    err = float((got.detach().cpu().double() - ref).abs().max())
    err32 = float((ref32.detach().double() - ref).abs().max())
    return err, err32, max(2.0 * err32, 1e-5 * max(1.0, float(ref.abs().max())))


def _run_case(case, lnc: int) -> bool:
    """One call on the device and on the CPU (float64 and float32 references); prints its errors."""
    import torch
    import torch.nn.functional as F

    shape, kw, out_scale, has_bias, activation = case
    vision = "nkilib.experimental.vision.interpolate_torch"
    mod = importlib.import_module(vision)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator=gen)
    b = torch.randn(shape[1], generator=gen) if has_bias else None
    refs = {}
    for dt in (torch.float64, torch.float32):
        xr = x.to(dt).requires_grad_()
        br = None if b is None else b.to(dt).requires_grad_()
        refs[dt] = (mod._epilogue_torch(F.interpolate(xr, **kw), out_scale, br, activation), xr, br)
    grad_out = torch.randn(refs[torch.float64][0].shape, generator=gen)
    for dt, (out, _, _) in refs.items():
        out.backward(grad_out.to(dt))

    class Model(torch.nn.Module):
        def forward(self, xx, bb, gg):
            y = mod.interpolate_neuron(xx, lnc=lnc, out_scale=out_scale, bias=bb, activation=activation, **kw)
            wrt = [xx] if bb is None else [xx, bb]
            grads = torch.autograd.grad(y, wrt, gg)
            return y, grads[0], grads[-1]

    fn = torch.compile(Model(), backend="neuron", dynamic=False)
    xd = x.to("neuron").requires_grad_()
    bd = None if b is None else b.to("neuron").requires_grad_()
    with torch.enable_grad():
        y, gx, gb = fn(xd, bd, grad_out.to("neuron"))
    (r64, x64, b64), (r32, x32, b32) = refs[torch.float64], refs[torch.float32]
    checks = [("out", *_errors(y, r64, r32)), ("grad_x", *_errors(gx, x64.grad, x32.grad))]
    if b64 is not None and b32 is not None:
        checks.append(("grad_b", *_errors(gb, b64.grad, b32.grad)))
    ok = all(err <= bar for _, err, _, bar in checks)
    detail = " ".join("%s %.1e (torch fp32 %.1e, bar %.1e)" % c for c in checks)
    print("OK  " if ok else "FAIL", shape, kw["mode"], activation, out_scale, "bias" if has_bias else "", detail)
    torch._dynamo.reset()
    return ok


def main():
    importlib.import_module("torch_neuronx")
    lnc = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    fails = sum(not _run_case(case, lnc) for case in CASES)
    print("failures:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
