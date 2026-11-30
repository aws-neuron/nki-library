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
Benchmark of the interpolate kernel against torch-neuronx's default lowering of F.interpolate and a copy floor, on
one trn2 NeuronCore (needs torch-neuronx; not collected by pytest).

Implementations (--impl):
    ours           nkilib experimental.vision.interpolate through torch.compile(backend="neuron")
    stock_compile  F.interpolate under torch.compile(backend="neuron") (the default lowering)
    stock_eager    F.interpolate on the neuron device, eager
    floor          an HBM-to-HBM copy that moves the call's input plus output bytes (reads and writes (in + out) / 2
                   bytes each), the fastest of several DMA splits
    ours_unfused   ours, then the --fuse epilogue as torch ops in the same graph
    ours_bwd       nkilib experimental.vision.interpolate_backward (grad_input for a random grad_output)
    stock_bwd      the ATen backward op of the call (upsample_*_backward, _adaptive_avg_pool2d_backward) under
                   torch.compile(backend="neuron"): torch-neuronx's lowering of the backward

Each run prints one JSON row per case (also appended to --out): the median wall time per call with a device
synchronize after every call (ms_sync), the time per call of --reps calls launched back to back before one
synchronize (ms), and the error against the float64 CPU reference (max_err) next to torch's own float32 error
(torch_fp32_err).

With --fuse every forward implementation is followed by silu(out + bias[c]) (a per-channel bias): fused into the
kernel for ours, as torch ops in the same compiled graph for the others.

    python interpolate_bench.py --impl ours --case near2x_512 [--case ...] [--reps 20] [--out FILE] [--fuse]
    python interpolate_bench.py --table FILE   # the results table of a JSONL file
"""

import argparse
import importlib
import json
import os
import time
from typing import Any

import numpy as np

# name: (input shape, F.interpolate keyword arguments)
CASES: dict[str, tuple[tuple[int, ...], dict[str, Any]]] = {
    "near2x_512": ((1, 512, 72, 128), {"scale_factor": 2.0, "mode": "nearest"}),
    "near2x_1280": ((1, 1280, 32, 32), {"scale_factor": 2.0, "mode": "nearest"}),
    "bil2x_256": ((1, 256, 64, 64), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}),
    "bil4x_256": ((1, 256, 64, 64), {"scale_factor": 4.0, "mode": "bilinear", "align_corners": False}),
    "bil8x_256": ((1, 256, 64, 64), {"scale_factor": 8.0, "mode": "bilinear", "align_corners": False}),
    "bil2x_2": ((1, 2, 270, 480), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}),
    "bil4x_2": ((1, 2, 270, 480), {"scale_factor": 4.0, "mode": "bilinear", "align_corners": False}),
    "bil8x_2": ((1, 2, 270, 480), {"scale_factor": 8.0, "mode": "bilinear", "align_corners": False}),
    "bil0.5x_uhd": ((1, 3, 2160, 3840), {"scale_factor": 0.5, "mode": "bilinear", "align_corners": False}),
    "bil_size_720p": ((1, 3, 1080, 1920), {"size": (720, 1280), "mode": "bilinear", "align_corners": False}),
    "bil_size_100x133": ((1, 64, 37, 50), {"size": (100, 133), "mode": "bilinear", "align_corners": False}),
    "bil_ac_128": ((1, 256, 64, 64), {"size": (128, 128), "mode": "bilinear", "align_corners": True}),
    "cub2x_256": ((1, 256, 64, 64), {"scale_factor": 2.0, "mode": "bicubic", "align_corners": False}),
    "cub_size_720p": ((1, 3, 1080, 1920), {"size": (720, 1280), "mode": "bicubic", "align_corners": False}),
    "cub_size_100x133": ((1, 64, 37, 50), {"size": (100, 133), "mode": "bicubic", "align_corners": False}),
    "area0.5x_256": ((1, 256, 64, 64), {"scale_factor": 0.5, "mode": "area"}),
    "area_size_7x7": ((1, 512, 37, 50), {"size": (7, 7), "mode": "area"}),
    "bil2x_1024_8": ((1, 1024, 8, 8), {"scale_factor": 2.0, "mode": "bilinear", "align_corners": False}),
    "aa0.5x_uhd": ((1, 3, 2160, 3840), {"scale_factor": 0.5, "mode": "bilinear", "antialias": True}),
    "aa_224_1080p": ((1, 3, 1080, 1920), {"size": (224, 224), "mode": "bilinear", "antialias": True}),
    "aacub_224_1080p": ((1, 3, 1080, 1920), {"size": (224, 224), "mode": "bicubic", "antialias": True}),
    "aa0.25x_256": ((1, 256, 64, 64), {"scale_factor": 0.25, "mode": "bilinear", "antialias": True}),
    "lcz0.5x_uhd": ((1, 3, 2160, 3840), {"scale_factor": 0.5, "mode": "lanczos", "antialias": True}),
    "lcz_224_1080p": ((1, 3, 1080, 1920), {"size": (224, 224), "mode": "lanczos", "antialias": True}),
    "lcz2x_256": ((1, 256, 64, 64), {"scale_factor": 2.0, "mode": "lanczos", "antialias": True}),
    "tri2x_16": ((1, 16, 16, 32, 32), {"scale_factor": 2.0, "mode": "trilinear", "align_corners": False}),
    "tri_size_unet": ((1, 4, 24, 48, 64), {"size": (32, 96, 128), "mode": "trilinear", "align_corners": False}),
    "near3d2x_16": ((1, 16, 16, 32, 32), {"scale_factor": 2.0, "mode": "nearest"}),
}

_DTYPES = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}


def _out_shape(shape, kw):
    import torch
    import torch.nn.functional as F

    return tuple(F.interpolate(torch.zeros(shape, device="meta"), **kw).shape)


def _floor_kernel(n_split: int):
    """An NKI kernel copying a [128, F] fp32 HBM tensor to a new HBM tensor in n_split DMAs along F."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def copy_floor(x):
        P, Fd = x.shape
        out = nl.ndarray((P, Fd), dtype=x.dtype, buffer=nl.shared_hbm)
        step = (Fd + n_split - 1) // n_split
        for i in range(n_split):
            f0 = i * step
            f1 = min(Fd, f0 + step)
            if f0 < f1:
                nisa.dma_copy(dst=out[0:P, f0:f1], src=x[0:P, f0:f1])
        return out

    return copy_floor


# the ATen backward op of each (mode, input rank); the linear modes also take align_corners
_ATEN_BACKWARD = {
    ("nearest", 4): "upsample_nearest2d_backward",
    ("bilinear", 4): "upsample_bilinear2d_backward",
    ("bicubic", 4): "upsample_bicubic2d_backward",
    ("nearest", 5): "upsample_nearest3d_backward",
    ("trilinear", 5): "upsample_trilinear3d_backward",
    ("bilinear-aa", 4): "_upsample_bilinear2d_aa_backward",
    ("bicubic-aa", 4): "_upsample_bicubic2d_aa_backward",
    ("lanczos-aa", 4): "_upsample_lanczos2d_aa_backward",
}


def build_backward(impl, case, dtype, dev):
    """(callables, device arguments, grad_output, kwargs) of a backward benchmark: grad_input of the case's call."""
    import torch
    import torch.nn as nn

    shape, kw = CASES[case]
    tdt = getattr(torch, _DTYPES[dtype])
    out_shape = _out_shape(shape, kw)
    rng = np.random.default_rng(1)
    g = torch.from_numpy(rng.standard_normal(out_shape).astype(np.float32)).to(tdt)
    if impl == "ours_bwd":
        wrap_nki = importlib.import_module("torch_neuronx.nki_hop").wrap_nki
        mod = importlib.import_module("nkilib.experimental.vision.interpolate")
        w = wrap_nki(mod.interpolate_backward)
        if int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1")) == 2:
            w = w[2]
        args = (
            tuple(shape),
            kw.get("size"),
            kw.get("scale_factor"),
            kw["mode"],
            kw.get("align_corners"),
            None,
            kw.get("antialias", False),
        )

        class B(nn.Module):
            def forward(self, gg):
                return w(gg, *args)

        return [torch.compile(B(), backend="neuron", fullgraph=True, dynamic=False)], (g.to(dev),), g, kw
    mode = kw["mode"]
    sf = kw.get("scale_factor")
    nd = len(shape) - 2
    scales = [None] * nd if sf is None else [float(v) for v in (sf if isinstance(sf, tuple) else (sf,) * nd)]
    if mode == "area":
        op = torch.ops.aten._adaptive_avg_pool2d_backward.default

        class S(nn.Module):
            def forward(self, gg):
                return op(gg, torch.empty(shape, dtype=gg.dtype, device=gg.device))

    else:
        key = mode + "-aa" if kw.get("antialias") else mode
        op = getattr(torch.ops.aten, _ATEN_BACKWARD[(key, len(shape))]).default
        extra = [] if mode == "nearest" else [bool(kw.get("align_corners"))]

        class S(nn.Module):
            def forward(self, gg):
                return op(gg, list(out_shape[2:]), list(shape), *extra, *scales)

    return [torch.compile(S(), backend="neuron", fullgraph=True, dynamic=False)], (g.to(dev),), g, kw


def _epilogue(t, bias):
    """The --fuse epilogue in torch: silu(t + bias[c])."""
    import torch.nn.functional as F

    return F.silu(t + bias.reshape((1, -1) + (1,) * (t.dim() - 2)))


def build(impl, case, dtype, dev, fuse=False):
    """
    (callables, device arguments, input, kwargs). fuse: the call is followed by silu(out + bias[c]), fused into the
    kernel (ours), or as torch ops after it in the same graph (ours_unfused, stock_compile, stock_eager).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    shape, kw = CASES[case]
    tdt = getattr(torch, _DTYPES[dtype])
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.standard_normal(shape).astype(np.float32)).to(tdt)
    bias = torch.from_numpy(rng.standard_normal(shape[1]).astype(np.float32)).to(tdt)
    if impl == "floor":
        out_shape = _out_shape(shape, kw)
        nbytes = (int(np.prod(shape)) + int(np.prod(out_shape))) * x.element_size()
        fd = max(1, nbytes // 2 // 4 // 128)
        xs = torch.zeros((128, fd), dtype=torch.float32)
        fns = []
        wrap_nki = importlib.import_module("torch_neuronx.nki_hop").wrap_nki
        for n_split in (1, 4, 16):
            w = wrap_nki(_floor_kernel(n_split))

            class Fl(nn.Module):
                def __init__(self, w):
                    super().__init__()
                    self.w = w

                def forward(self, xx):
                    return self.w(xx)

            fns.append(torch.compile(Fl(w), backend="neuron", fullgraph=True, dynamic=False))
        return fns, (xs.to(dev),), x, kw
    if impl in ("ours", "ours_unfused"):
        wrap_nki = importlib.import_module("torch_neuronx.nki_hop").wrap_nki
        mod = importlib.import_module("nkilib.experimental.vision.interpolate")
        w = wrap_nki(mod.interpolate)
        if int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1")) == 2:
            w = w[2]
        args = (
            kw.get("size"),
            kw.get("scale_factor"),
            kw["mode"],
            kw.get("align_corners"),
            None,
            kw.get("antialias", False),
        )
        fused = fuse and impl == "ours"
        after = fuse and impl == "ours_unfused"

        class M(nn.Module):
            def forward(self, xx, bb):
                if fused:
                    return w(xx, *args, 1.0, bb, "silu")
                o = w(xx, *args)
                if after:
                    o = _epilogue(o, bb)
                return o

        fn = torch.compile(M(), backend="neuron", fullgraph=True, dynamic=False)
        return [fn], (x.to(dev), bias.to(dev)), x, kw

    class S(nn.Module):
        def forward(self, xx, bb):
            o = F.interpolate(xx, **kw)
            if fuse:
                o = _epilogue(o, bb)
            return o

    fn = S()
    if impl == "stock_compile":
        fn = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
    return [fn], (x.to(dev), bias.to(dev)), x, kw


def time_fn(fn, args, reps, warmup, sync):
    o = fn(*args)
    sync()
    for _ in range(warmup):
        o = fn(*args)
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        o = fn(*args)
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    t0 = time.perf_counter()
    for _ in range(reps):
        o = fn(*args)
    sync()
    batched = (time.perf_counter() - t0) * 1e3 / reps
    return o, ts[len(ts) // 2], ts[0], batched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl")
    ap.add_argument("--case", action="append", default=[])
    ap.add_argument("--dtype", default="fp32", choices=sorted(_DTYPES))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="interpolate_bench.jsonl")
    ap.add_argument("--tag", default="")
    ap.add_argument("--table")
    ap.add_argument("--fuse", action="store_true", help="follow the call by silu(out + bias[c]) (see build)")
    a = ap.parse_args()
    if a.table:
        print_table(a.table)
        return
    import torch
    import torch.nn.functional as F

    torch_neuronx = importlib.import_module("torch_neuronx")
    torch._dynamo.config.recompile_limit = 1000  # ty: ignore[invalid-assignment]
    torch._dynamo.config.cache_size_limit = 1000
    torch.set_grad_enabled(False)
    dev = torch.device("neuron")
    for case in a.case or list(CASES):
        shape, kw = CASES[case]
        row = {
            "case": case,
            "impl": a.impl,
            "tag": a.tag,
            "shape": list(shape),
            "kw": kw,
            "dtype": a.dtype,
            "lnc": int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1")),
            "fuse": a.fuse,
            "torch_neuronx": getattr(torch_neuronx, "__version__", "?"),
        }
        try:
            t_build = time.perf_counter()
            backward = a.impl in ("ours_bwd", "stock_bwd")
            if backward:
                fns, args, x, kw = build_backward(a.impl, case, a.dtype, dev)
            else:
                fns, args, x, kw = build(a.impl, case, a.dtype, dev, a.fuse)
            # the fastest of the implementation's variants (the floor's DMA splits)
            timed = [time_fn(fn, args, a.reps, a.warmup, torch_neuronx.synchronize) for fn in fns]
            fi = min(range(len(timed)), key=lambda i: timed[i][3])
            o, ms_sync, ms_min, ms = timed[fi]
            row.update(
                ms=round(ms, 4),
                ms_sync=round(ms_sync, 4),
                ms_sync_min=round(ms_min, 4),
                build_s=round(time.perf_counter() - t_build, 1),
                status="ok",
            )
            if a.impl == "floor":
                row["floor_split"] = (1, 4, 16)[fi]
            elif backward:
                shape = CASES[case][0]

                def grad(gt, dt, shape=shape, kw=kw):
                    with torch.enable_grad():
                        xr = torch.zeros(shape, dtype=dt, requires_grad=True)
                        F.interpolate(xr, **kw).backward(gt.to(dt))
                    assert xr.grad is not None
                    return xr.grad.double()

                ref = grad(x.double(), torch.float64)
                r32 = grad(x.float(), torch.float32)
                row.update(
                    max_err=float((o.cpu().double() - ref).abs().max()), torch_fp32_err=float((r32 - ref).abs().max())
                )
            else:
                ref = F.interpolate(x.double(), **kw)
                r32 = F.interpolate(x.float(), **kw).double()
                if a.fuse:
                    b = args[1].cpu()
                    ref = _epilogue(ref, b.double())
                    r32 = _epilogue(r32.float(), b.float()).double()
                got = o.cpu().double()
                row.update(
                    max_err=float((got - ref).abs().max()),
                    torch_fp32_err=float((r32 - ref).abs().max()),
                    exact_vs_torch=not a.fuse and bool(torch.equal(o.cpu(), F.interpolate(x, **kw))),
                )
                get_fb = getattr(torch_neuronx, "get_fallback_ops", None)
                fallback = [] if get_fb is None else [str(v) for v in (get_fb() or [])]
                if fallback:
                    row.update(status="cpu_fallback", fallback_ops=fallback)
        except Exception as e:  # noqa: BLE001
            row.update(status="FAILED", error=str(e).split("\n")[0][:300])
        print("IB " + json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


def print_table(path):
    """Markdown table of the latest row per (case, impl, dtype, lnc) in a JSONL file: default lowering, kernel and
    floor in ms, and the kernel's ratios to both."""
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status") == "ok":
            rows[(r["case"], r["impl"], r["dtype"], r["lnc"])] = r
    keys = sorted({(k[0], k[2], k[3]) for k in rows}, key=lambda k: (list(CASES).index(k[0]), k[1], k[2]))
    print("| case | dtype | LNC | default (ms) | kernel (ms) | floor (ms) | kernel / floor | speedup | max err |")
    print("|---|---|---|---|---|---|---|---|---|")
    for case, dt, lnc in keys:
        st = rows.get((case, "stock_compile", dt, lnc)) or rows.get((case, "stock_compile", dt, 1))
        ou = rows.get((case, "ours", dt, lnc))
        fl = rows.get((case, "floor", dt, 1))

        def ms(r):
            return "-" if r is None else "%.3f" % r["ms"]

        ratio = "-" if ou is None or fl is None else "%.2f" % (ou["ms"] / fl["ms"])
        spd = "-" if ou is None or st is None else "%.0fx" % (st["ms"] / ou["ms"])
        err = "-" if ou is None else "%.1e" % ou["max_err"]
        print(f"| {case} | {dt} | {lnc} | {ms(st)} | {ms(ou)} | {ms(fl)} | {ratio} | {spd} | {err} |")


if __name__ == "__main__":
    main()
