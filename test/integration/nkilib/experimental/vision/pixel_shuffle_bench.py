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
Benchmark of the pixel_shuffle and pixel_unshuffle kernels against torch-neuronx's lowering of the same ops and a copy
floor, on one trn2 NeuronCore (needs torch-neuronx; not collected by pytest).

Implementations (--impl):
    ours           nkilib experimental.vision.pixel_shuffle / pixel_unshuffle through torch.compile(backend="neuron")
    stock          F.pixel_shuffle / F.pixel_unshuffle under torch.compile(backend="neuron") (the default lowering)
    floor          an HBM-to-HBM copy of the call's bytes in 16 DMAs (reads and writes the tensor once)
    autograd       pixel_shuffle_neuron / pixel_unshuffle_neuron forward and backward against torch, bit for bit

Each run prints one JSON row per case (also appended to --out): the time per call of --reps calls launched back to
back before one synchronize (ms), and whether the output equals torch's bit for bit. --prof DIR also writes a device
profile of one call per case (neuron-profile reads its device time).

    python pixel_shuffle_bench.py --impl ours [--case shuf2_256 ...] [--dtype bf16] [--prof DIR] [--out FILE]
"""

import argparse
import importlib
import json
import os
import time

import numpy as np

# name: (op, input shape, factor)
CASES: dict[str, tuple[str, tuple[int, ...], int]] = {
    "shuf2_256": ("shuffle", (1, 256, 180, 320), 2),  # an x2 super-resolution upsampler to 360 x 640
    "shuf2_1080p": ("shuffle", (1, 12, 540, 960), 2),  # the last x2 upsampler of a 1080p RGB output
    "shuf3_1080p": ("shuffle", (1, 27, 360, 640), 3),  # ESPCN x3 to 1080p
    "shuf4_64": ("shuffle", (1, 64, 64, 64), 4),
    "unsh2_640": ("unshuffle", (1, 3, 640, 640), 2),  # a space-to-depth stem (YOLO focus)
    "unsh2_128": ("unshuffle", (1, 16, 128, 128), 2),  # a 2 x 2 latent patchify
    "unsh4_224": ("unshuffle", (8, 3, 224, 224), 4),  # a 4 x 4 patch stem
    "unsh2_256": ("unshuffle", (1, 64, 256, 256), 2),
}
_DTYPES = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}


def _floor_kernel():
    """An NKI kernel copying a [128, F] HBM tensor to a new HBM tensor in 16 DMAs along F."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def copy_floor(x):
        P, Fd = x.shape
        out = nl.ndarray((P, Fd), dtype=x.dtype, buffer=nl.shared_hbm)
        step = (Fd + 15) // 16
        for i in range(16):
            f0 = i * step
            f1 = min(Fd, f0 + step)
            if f0 < f1:
                nisa.dma_copy(dst=out[0:P, f0:f1], src=x[0:P, f0:f1])
        return out

    return copy_floor


def _compiled(fn):
    """fn under torch.compile(backend="neuron")."""
    import torch
    import torch.nn as nn

    class Model(nn.Module):
        def forward(self, *args):
            return fn(*args)

    return torch.compile(Model(), backend="neuron", fullgraph=True, dynamic=False)


def _reference(op: str, x, r: int):
    """torch's op on the CPU."""
    import torch.nn.functional as F

    return F.pixel_shuffle(x, r) if op == "shuffle" else F.pixel_unshuffle(x, r)


def build(impl: str, case: str, x):
    """(compiled callable, its device input)."""
    import torch

    op, shape, r = CASES[case]
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    if impl == "floor":
        cols = max(1, x.numel() // 128)
        return _compiled(importlib.import_module("torch_neuronx.nki_hop").wrap_nki(_floor_kernel())), torch.zeros(
            (128, cols), dtype=x.dtype
        )
    if impl == "ours":
        mod = importlib.import_module("nkilib.experimental.vision.pixel_shuffle")
        kern = importlib.import_module("torch_neuronx.nki_hop").wrap_nki(
            mod.pixel_shuffle if op == "shuffle" else mod.pixel_unshuffle
        )
        if lnc == 2:
            kern = kern[2]
        return _compiled(lambda t: kern(t, r)), x
    return _compiled(lambda t: _reference(op, t, r)), x


def _autograd(case: str, x) -> dict:
    """The wrapper's forward and backward on the device against torch's, bit for bit."""
    import torch

    op, shape, r = CASES[case]
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    mod = importlib.import_module("nkilib.experimental.vision.pixel_shuffle_torch")
    wrapper = mod.pixel_shuffle_neuron if op == "shuffle" else mod.pixel_unshuffle_neuron
    grad_out = torch.randn(_reference(op, x, r).shape).to(x.dtype)

    class Model(torch.nn.Module):
        def forward(self, xx, gg):
            y = wrapper(xx, r, lnc=lnc)
            (gx,) = torch.autograd.grad(y, [xx], gg)
            return y, gx

    fn = torch.compile(Model(), backend="neuron", dynamic=False)
    xd = x.to("neuron").requires_grad_()
    with torch.enable_grad():
        y, gx = fn(xd, grad_out.to("neuron"))
    xr = x.clone().requires_grad_()
    with torch.enable_grad():
        ref = _reference(op, xr, r)
        ref.backward(grad_out)
    return {
        "exact": bool(torch.equal(y.detach().cpu(), ref.detach())),
        "grad_exact": bool(torch.equal(gx.cpu(), xr.grad)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True, choices=["ours", "stock", "floor", "autograd"])
    ap.add_argument("--case", action="append", default=[])
    ap.add_argument("--dtype", default="fp32", choices=sorted(_DTYPES))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--prof")
    ap.add_argument("--out", default="pixel_shuffle_bench.jsonl")
    a = ap.parse_args()
    import torch

    torch_neuronx = importlib.import_module("torch_neuronx")
    torch.set_grad_enabled(False)
    tdt = getattr(torch, _DTYPES[a.dtype])
    for case in a.case or list(CASES):
        op, shape, r = CASES[case]
        x = torch.from_numpy(np.random.default_rng(0).standard_normal(shape).astype(np.float32)).to(tdt)
        row = {"case": case, "impl": a.impl, "shape": list(shape), "factor": r, "op": op, "dtype": a.dtype}
        row["lnc"] = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
        try:
            if a.impl == "autograd":
                row.update(_autograd(case, x), status="ok")
            else:
                fn, xin = build(a.impl, case, x)
                xd = xin.to("neuron")
                for _ in range(4):
                    o = fn(xd)
                torch_neuronx.synchronize()
                if a.prof:
                    profile = importlib.import_module("torch.profiler").profile
                    prof_mod = importlib.import_module("torch_neuronx.profiling")
                    out_dir = os.path.join(a.prof, f"{a.impl}__{case}__{a.dtype}__0")
                    os.makedirs(out_dir, exist_ok=True)
                    config = prof_mod.NeuronConfig(
                        modes=[prof_mod.ProfileMode.DEVICE],
                        profile_output_dir=out_dir,
                        neff_cache_dir="/tmp/neff_cache",
                    )
                    with profile(experimental_config=config):
                        o = fn(xd)
                        torch_neuronx.synchronize()
                t0 = time.perf_counter()
                for _ in range(a.reps):
                    o = fn(xd)
                torch_neuronx.synchronize()
                row.update(ms=round((time.perf_counter() - t0) * 1e3 / a.reps, 4), status="ok")
                if a.impl != "floor":
                    row["exact"] = bool(torch.equal(o.cpu(), _reference(op, x, r)))
        except Exception as e:  # noqa: BLE001
            row.update(status="FAILED", error=str(e).split("\n")[0][:300])
        print("PSB " + json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        torch._dynamo.reset()


if __name__ == "__main__":
    main()
