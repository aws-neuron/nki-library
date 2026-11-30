# interpolate: design note

`interpolate.py` computes `torch.nn.functional.interpolate` on a trn2 NeuronCore without gathers. Resize
coordinates depend only on shapes and options, so every tap position and weight is known when the kernel is traced.
The kernel turns them into static access patterns and constant weights.

## Planner (host and trace time)

The planner lives in `_interpolate_planner.py`, the kernel and `interpolate_supported` in `interpolate.py`.
`plan_axis` runs PyTorch's float32 coordinate arithmetic for every output index of an axis (`torch_row`: the
scale from `scale_factor` or the sizes, `align_corners`, the source clamp at 0, the `n_out == n_in` and
`n_out == 2 n_in` nearest special cases, `floorf`). The planner is pure Python, rounding to float32 by arithmetic
(`f32`), so it runs on the host and while the kernel is traced. It then looks for a period: the smallest p (at most
16) with p consecutive outputs whose taps repeat, shifted by q inputs (q/p is the float32 scale as a small
fraction). A template from period 1 of an unbounded axis gives each phase r its taps `[(offset, weight)]`. The plan
holds only if, for every output, the template with indices clamped into the input equals PyTorch's operator row.
Nearest indices must match exactly. Linear weights may differ by at most 8 units in the last place of the source
coordinate, the size of PyTorch's own float32 coordinate drift. Area (adaptive average pooling) has exact integer
windows, so its period is the reduced fraction n_out / n_in. An axis without a period, or with more than 16 taps per
output, sends the whole call to the banded path below.

| Axis | Period | Example |
|---|---|---|
| identity (`n_out == n_in`) | p = q = 1, one tap | no pass |
| integer up-scale s | p = s, q = 1 | 2x bilinear: phase 0 = 1/4 x[k-1] + 3/4 x[k], phase 1 = 3/4 x[k] + 1/4 x[k+1] |
| integer down-scale d | p = 1, q = d | nearest and odd bilinear d: one tap; even bilinear d: two taps of 1/2 |
| rational | p, q <= 16 | 1.5x: p = 3, q = 2; 1080 -> 720: p = 2, q = 3 |
| area, integer down-scale d | p = 1, q = d | d taps of 1/d |
| bicubic | as linear | four taps (A = -0.75), indices clamped into the input, no clamp of the source at 0 |

`interpolate_supported(...) -> (bool, reason)` runs `plan_call`, the same function the kernel asserts on, with
trn2's SBUF size: options (F.interpolate's own argument rules), periods or bands, SBUF fit and the unroll budgets.

## Layout and passes

Units are (plane `n*C + c`, block of G periods of H). One unit is one partition, and a step is a tile of up to 128
units times one column chunk. Two tile layouts are used, whichever gives fewer DMAs:

- **Block-major** (many planes): the partitions of a group share one block. Their windows clamp the same rows, so
  each group needs one DMA for the in-plane rows and one per clamped row.
- **Plane-major** (few planes, e.g. a 3-channel frame): consecutive blocks of a plane on consecutive partitions.
  Each plane makes up to three groups: its first block, its interior blocks and its last block.

Each partition loads its window of input rows (`q*k + lo .. q*(k+G-1) + hi`) as whole-row runs. The DMA reads
windows that overlap between partitions directly, so no partition-to-partition compute is needed. Rows outside
the plane are DMA'd copies of its first or last row. A down-scale whose taps stay inside their period loads only
the rows it uses. Columns outside the input are replicated on-chip into pad columns, which is uniform across
partitions.

A 2-tap phase is two instructions on strided views. The Scalar Engine writes `w1 * x[off1]` into the destination,
and the Vector Engine then adds `w0 * x[off0]` in place (`scalar_tensor_tensor`). One pass (H or W) writes an
fp32 intermediate and the other writes the output tile. The order comes from the cost model, because element-strided
W views cost 1.75x as much as row-strided H views. The phases interleave in SBUF, so each partition stores its output
rows as contiguous runs. A 16-bit output's last pass writes fp32, then one contiguous copy rounds it once (strided
16-bit writes run 2-3x slower). Nearest has one tap of weight 1, so it is a copy: one instruction per run of phases
with the same offset, replicated through stride-0 (broadcast) source patterns, split by rows between the two engines.
GpSimd stays idle: every DMA has hardware-DGE descriptors. Static descriptors cost host time on every call through
torch-neuronx, where the runtime copies their buffers in again before each execution (0.26 to 1.5 ms per call,
measured, more than the device time they save), and GpSimd-built (software DGE) ones measured slower. The hardware
DGE splits a DMA's partitions evenly over the largest number of its 16 DMA engines that divides their count, so a
prime count (the 127 interior blocks of a plane-major tile) puts the whole DMA on one engine. `dge_pieces` cuts
such a DMA into a multiple of 16 partitions and the rest.

`_plan_blocking` picks the column chunk (the whole width unless one period of rows does not fit two buffer sets),
then G and the pass order with `_estimate_ns`. That model adds the steps' pace (the slowest of the engines and
the DMA), a fixed cost per step, and one step's load and store for pipeline fill and drain. Buffer sets (2 to 4)
rotate across the unrolled steps. At LNC=2 each program takes half of the steps and loads its own neighbour rows.

## Banded path

`plan_band` (planner) and `_banded` (kernel) handle the calls without a period on some axis. Per axis the planner
takes PyTorch's operator rows and cuts the outputs greedily into chunks whose inputs span at most 128: at most 128
outputs per H chunk (they become the stationary free axis of the second matmul) and 512 per W chunk (one fp32 PSUM
bank). `_band_matrix` writes the chunks' blocks into two float32 arrays, `[128, H chunks, 128]` and
`[128, W chunks, 512]`, while the kernel is traced. `nl.shared_constant` puts them in HBM, and one DMA each keeps
them resident in SBUF.

Per (group of planes, H chunk) one DMA loads the chunk's input rows of every plane in the group, H rows on the
partitions. 16-bit inputs are widened to fp32 on the Vector Engine, since fp32 matmuls need both operands in fp32.
For each plane and W chunk, `T = x[rows, cols]^T MH_block` (stationary x, `[cols, H outputs]` in PSUM) is evicted by
the Scalar Engine, then `out = T^T MW_block` (stationary T, `[H outputs, W outputs]` in PSUM) is evicted by the Vector
Engine into the group's output tile. One DMA then stores it, H outputs on the partitions. When one W chunk spans
the whole width, `pack = min(128 / W, 512 / Wo)` planes share each matmul pair: side by side in the first
stationary, their transposes stacked on the partitions, against a block-diagonal W operator. The planner keeps at
least four loads per program, so loads, matmuls and stores overlap. At LNC=2 the programs split the
(plane group, H chunk) steps.

The work is two fp32 matmuls per (plane pack, H chunk, W chunk), proportional to the taps rather than to the axis
length. Measured on the two benchmark calls without a period: (1,64,37,50) -> (100,133) and `align_corners=True`
(1,256,64,64) -> (128,128). Before packing and pipelining, the per-plane version ran at 0.125 and 0.313 ms of device
time; with them, 0.085 and 0.151 ms, against 0.203 and 0.213 ms for torch-neuronx's lowering. Tensor Engine time
dominates the second call (66% busy), since fp32 matmuls take several passes.

## 5-D input

`_plan_volume` splits `[N, C, D, H, W] -> [N, C, Do, Ho, Wo]` into an (H, W) stage over N C D planes and a D stage
over N C planes of D rows by H W (or Ho Wo) columns, both ordinary 2-D plans (polyphase or banded; trilinear's
per-axis taps are linear ones). It orders them to keep the intermediate smaller, and drops a stage whose axes keep
their sizes. The first stage writes an fp32 intermediate in shared HBM (plans carry separate input and output
element sizes for it), so the output is rounded once. At LNC=2 both programs write their halves of the
intermediate, then `nisa.core_barrier` holds both until the other has finished, before the second stage reads it.
A program without steps allocates nothing. It still makes every shared constant (`nl.shared_constant`) that the
other program makes, in the same order: the two programs share their constants by the order in which they make them,
so a program that skipped one would read the other program's next constant in place of each later one.

Measured, fp32, wall ms: trilinear 2x (1,16,16,32,32) 0.212 at LNC=1 and 0.094 at LNC=2, against 83.5 for
torch-neuronx's lowering; (1,4,24,48,64) -> (32,96,128) 0.352 and 0.103, and nearest 3-D 2x 0.091, where the default
lowering fails to compile.

## Antialias
`antialias=True` (bilinear, bicubic and lanczos, as PyTorch allows) is a different operator with the same
structure: each axis's rows come from `_aa_row`, a port of PyTorch's `_compute_indices_min_size_weights_aa`. The
filter is a triangle (bilinear), Keys' cubic with A = -0.5 (bicubic) or the Lanczos-3 windowed sinc
`sinc(x) sinc(x / 3)` on [-3, 3) (lanczos, Pillow's LANCZOS). Its support is `interp_size / 2` (1, 2 or 3),
widened by the scale when down-scaling, and it is centred at `scale (o + 0.5)`, clipped to the axis and normalized
to sum 1. The planner computes it in float64 and rounds each weight once to float32; the rows match PyTorch's
float64 operator within 2^-23 on 1,320 axis cases. An axis that keeps its size is a copy, as in PyTorch.
The rows then go through the usual planner as modes `bilinear-aa`, `bicubic-aa` and `lanczos-aa`, with no new
device code. PyTorch has lanczos only with `antialias=True` and `align_corners=False`, on 4-D input and on the CPU
(float32 and float64); the kernel takes the same options, in fp32, bf16 and fp16.
Bilinear up-scales are periodic and their edges clamp, so they take the polyphase path. Down-scales, and bicubic
and lanczos up-scales, renormalize their edge windows, which no clamped template reproduces, so they take the
banded path (or the small-plane path for small planes). The backward follows the same rule.
Measured, trn2, fp32, wall ms at LNC=1 (default lowering / kernel / copy floor):

| Call | Default | Kernel | Floor |
|---|---:|---:|---:|
| bilinear 0.5x (1,3,2160,3840) | 7.820 | 1.562 | 0.215 |
| bilinear (1,3,1080,1920) -> 224x224 | 0.371 | 0.354 | 0.083 |
| bicubic (1,3,1080,1920) -> 224x224 | compile failed | 0.370 | 0.082 |
| bilinear 0.25x (1,256,64,64) | 0.106 | 0.104 | 0.084 |

The backward of the same calls: 7.560 / 0.743, 0.348 / 0.276, compile failed / 0.276 and 0.144 / 0.090 ms.
Lanczos, measured the same way. torch-neuronx has no lowering of `_upsample_lanczos2d_aa` or of its backward
("failed to legalize operation"), so the default fails to compile:
| Call | Kernel LNC=1 | Kernel LNC=2 | Floor |
|---|---:|---:|---:|
| lanczos 0.5x (1,3,2160,3840) | 1.932 | 1.043 | 0.215 |
| lanczos (1,3,1080,1920) -> 224x224 | 0.444 | 0.258 | 0.122 |
| lanczos 2x (1,256,64,64) | 0.155 | 0.101 | 0.103 |
The backward of the same calls: 0.778 / 0.454, 0.271 / 0.160 and 0.222 / 0.126 ms at LNC 1 / 2.

The down-scales are Tensor Engine bound: 67-74% busy at 0.348 ms of device time for the 224 x 224 resize. A
contraction spans at most 128 inputs, and an 8.6x down-scale's window is about 17 inputs per output, so each matmul
produces only about 13 outputs per axis while paying 64 fixed columns. The kernel ties the default lowering on the
224 x 224 and 0.25x calls (which also run on matmuls) instead of beating it. Two ideas are not implemented: a
polyphase path with renormalized edge outputs (an edge fix-up after the interior), and matmuls with the operator as
stationary so the moving side carries more columns.

## Backward

`interpolate_backward(grad_output, input_size, ...)` computes the input gradient of a forward call. The backward of
a resize is its transpose: `grad_input[m] = MH grad_output[m] MW^T`. Each axis's transposed rows list, for each input
index, the outputs that read it and their float32 weights. There is no scatter: every input gathers its outputs'
gradients, so there is no accumulation order to manage. `interpolate_backward_supported` gives the host check, and
`interpolate_neuron` wraps both kernels in one autograd function.

The backward is planned like a forward call over the gradients, and the same time models pick its path:

- **Polyphase:** a forward period of p outputs per q inputs transposes to q outputs per p inputs.
  `_transposed_axis` takes a middle period of the transposed rows as the template and checks it against every row
  with clamped taps, as `plan_axis` checks the forward. Nearest and area integer scales, bilinear 2x and rational
  down-scales pass. Bilinear 4x and 8x do not: their clamped edge outputs pile onto input 0, which no clamped template
  reproduces, so they take the banded path. An input that no output reads (a nearest down-scale) also rules out the
  polyphase path.
- **Banded:** any backward with transposed rows spanning at most 128 gradients per axis.
- **Small-plane:** gradient planes of at most 128 elements (below).
- **5-D:** `_plan_volume(..., backward=True)` runs the forward call's two stages in reverse, each as its backward
  plan, through the fp32 intermediate and its core barrier, in the order that keeps the intermediate smaller.
  Measured at LNC=1: trilinear 2x of (1,16,16,32,32) takes 0.152 ms against 1771 ms for torch-neuronx's
  `upsample_trilinear3d_backward`. torch-neuronx fails to compile the backward of (1,4,24,48,64) -> (32,96,128)
  (0.144 ms here) and of a 3-D nearest 2x (0.092 ms here).

Measured device time, trn2, fp32, ms (before this change every backward was banded):

| Backward of | LNC=1 before | LNC=1 now | LNC=2 before | LNC=2 now |
|---|---:|---:|---:|---:|
| nearest 2x (1,512,72,128) | 1.423 | 0.252 | 0.746 | 0.181 |
| bilinear 2x (1,256,64,64) | 0.211 | 0.137 | 0.123 | 0.092 |
| bilinear 2x (1,2,270,480) | 0.113 | 0.054 | 0.076 | 0.049 |
| bilinear 0.5x (1,3,2160,3840) | 0.687 | 0.320 | 0.399 | 0.214 |
| area (1,512,37,50) -> 7x7 | 0.449 | 0.055 | 0.240 | 0.045 |
| bilinear 2x (1,1024,8,8) | 0.108 | 0.053 | 0.068 | 0.040 |

## Small-plane path

When an input plane has at most 128 elements, the whole resize of a plane is one contraction:
`out[m, :] = x[m, :] K` with `K = kron(MH^T, MW^T)`, `[H W, Ho Wo]`, built on the host from the banded plan's
PyTorch rows (`_kron_matrix`) and kept in SBUF (at most 8192 output columns). Planes go on the output partitions,
128 per tile:

1. One contiguous load of the tile's planes, `[planes, H W]`.
2. A Tensor Engine transpose against a resident identity, to `[H W, planes]`. fp32 products by 1.0 are exact.
3. One fp32 matmul per 512 output columns, evicted alternately on the Vector and Scalar Engines, with the
   epilogue's per-partition bias column when there is one.
4. One contiguous store per run of output planes.

`K` is dense over a plane, so its cost is bounded by the 128-row contraction rather than by the taps. This path
exists for small planes, where the banded path's 7-row loads fill only 7 partitions. It is chosen by its time model
(`estimate_kron_ns`), under the same 0.65 margin against the polyphase estimate as the banded path. Area pooling to
7 x 7 backward went from 0.449 to 0.055 ms (default lowering: 0.137 ms wall), and a bilinear 2x of (1,1024,8,8) from
0.046 to 0.032 ms.

## Fused epilogue and output slice

`interpolate(..., out_scale, bias, activation, out, out_channel_offset)` applies
`activation(out_scale * resized + bias[c])` to each output tile in SBUF before its store, and can write the result
into channels `out_channel_offset .. + C` of a larger `out` tensor (a `torch.cat` of resized maps without the copy).
Activations: none, relu, sigmoid, tanh, silu and gelu (erf). The Scalar Engine's `gelu_apprx_tanh` measured 2e-5
from float64, outside the fp32 bar, so it is not offered. 3-D and 4-D input only.

- Polyphase path: partitions hold planes, so the bias is a per-partition column per tile. In a block-major tile,
  partition i holds channel `(first plane + i) % C`. That holds even when several blocks share a tile, because the
  planes are then a multiple of C. The column is one or two DMAs of consecutive channels plus doubling copies
  between partitions, and it is rebuilt only when the tile's first channel changes. A plane-major tile has one
  stride-0 DMA per plane. The epilogue replaces a 16-bit output's rounding copy, so it is free there. On an fp32 or
  nearest tile it adds one in-place pass. Rows of that pass are split between the Scalar Engine (`activation` with
  the bias column) and the Vector Engine (`tensor_scalar`) when the epilogue needs no activation table (scale, bias,
  relu). Identity axes with an epilogue run as a tiled nearest plan instead of the DMA copy.
- Banded path: H outputs are on the partitions, so the bias varies along the free axis per plane. A resident
  `[128, C]` fp32 table (one partition-broadcast DMA, at most 8192 channels, kept out of the SBUF budget) gives
  each plane's column. The epilogue is the PSUM eviction of the second matmul. Without a bias it is one Scalar
  Engine `activation` per pack. With a bias only it is one Vector Engine `scalar_tensor_tensor` against broadcast
  channel columns. With both it is one `activation` per plane. When the eviction takes the Scalar Engine, the first
  matmul's eviction moves to the Vector Engine.
- Slice: stores address plane `n * total + offset + c` and are cut at batch boundaries. The other channels of `out`
  are not touched.

Measured with `silu(out + bias[c])`, LNC=1, fp32, wall ms (fused / kernel then torch ops in the same graph /
torch-neuronx default lowering of all three ops): nearest 2x (1,512,72,128) 0.28 / 0.64 / 56.6; bilinear 2x
(1,256,64,64) 0.13 / 0.19 / 0.23; 1080p -> 720p 0.15 / 0.18 / 2.42; (1,64,37,50) -> (100,133) 0.10 / 0.12 / 0.22;
align_corners=True 64 -> 128 0.17 / 0.24 / 0.23.

### Autograd through the epilogue

`interpolate_neuron(..., out_scale, bias, activation)` runs the fused forward kernel and a backward of float32 torch
ops plus `interpolate_backward`. The activation's derivative comes from the saved output for relu, sigmoid and tanh.
For silu and gelu it comes from the pre-activation, which the backward recomputes with the kernel minus its
activation, so the forward saves no extra tensor. The bias gradient is the sum over N and the spatial axes.
`interpolate_backward` runs on `out_scale` times the result. `interpolate_neuron_check.py` checks the output, input
gradient and bias gradient on trn2 against float64 CPU autograd: 7 calls (every activation, polyphase, banded,
small-plane, antialias and 5-D) at LNC 1 and 2, all within twice torch's own fp32 error.

## Choosing a path

A call with an axis without a period takes the banded path. A call with both axes periodic is planned both ways,
and the banded plan wins when `estimate_band_ns` is below 0.65 of `estimate_poly_ns`. The banded estimate counts
fp32 matmul columns (2.3 ns each, 64 fixed per matmul) against the DMA bytes; the polyphase estimate is
`_estimate_ns` of the chosen blocking. The 0.65 margin covers the two models' ranking errors measured on 9
benchmark calls; the largest was 1080p -> 720p bicubic, estimated 0.31 (banded) against 0.33 ms and measured 0.42
against 0.29 ms. Bicubic 2x on (1,256,64,64) goes banded (0.154 against 0.226 ms at LNC=1).

`_choose_plan` makes the choice for forward and backward calls. A matmul plan (banded, or small-plane when the input
planes have at most 128 elements) replaces the polyphase plan only below 0.65 of its estimate. Between the two
matmul plans the lower estimate wins, and a call without a polyphase plan takes the better matmul plan.

## Limits

- trn2 only; fp32, bf16 and fp16 input; arithmetic in fp32, output rounded once.
- Modes: nearest, nearest-exact, bilinear, bicubic and lanczos (4-D), linear (3-D), trilinear (5-D), area.
  Rejected: `antialias=True` with modes other than bilinear, bicubic and lanczos; lanczos without it or with
  `align_corners=True` (as in PyTorch); the fused epilogue and output slice on 5-D input; a bias of more than 8192
  channels on the banded path. The epilogue's backward is in torch ops inside
  `interpolate_neuron` (the kernel itself has none).
- The banded path rejects an output that reads more than 128 inputs on an axis (linear down-scales past about 64x,
  area windows of more than 128), operators that would fill more than half of SBUF, and more than 8192 matmuls per
  program.
- Sizes below 2^24, rows below 2^31, at most 2048 unrolled steps per program on the polyphase path.
- Performance (see the benchmark table in the commit message): every benchmark shape beats the default lowering.
  Within 2x of an HBM-to-HBM copy floor: nearest, 2x, 0.5x and 1080p -> 720p. Above it, at 2.2-2.9x: 4x and 8x
  bilinear. Those are Vector Engine bound; every output of a 2-tap pass costs one Vector Engine instruction element,
  and the floor's HBM-to-HBM copy moves bytes about 1.5x faster than any HBM-to-SBUF-to-HBM path.
- Tried against that bound and refuted (trn2, LNC=1):
  - Forcing the banded Tensor Engine path. Bilinear 4x (1,256,64,64) took 0.47 ms against 0.29, 8x took 2.60
    against 0.97, and 8x (1,2,270,480) took 0.62 against 0.35. 4x (1,2,270,480) tied at 0.134 against 0.139.
  - Rewriting the W pass as `a + w (b - a)`, which is one Vector Engine op per output with the Scalar Engine idle.
    It ran at the same speed as the current product-plus-FMA pair (0.020 against 0.021 ms per 8x pass of
    128 x 16 x 512), so the Scalar Engine's products save the Vector Engine nothing.
  - Giving some phases to GpSimd (Scalar Engine product, GpSimd add). It was slower (0.022-0.031 ms) because GpSimd
    contends with the Vector Engine.
  - Finishing phases on the Scalar Engine alone. Its `tensor_tensor` is not available (vector or GpSimd only), and
    `activation` adds only a per-partition bias, so the Scalar Engine cannot sum two tensors.

  Every 2-tap output therefore needs one Vector Engine write, and these calls stay at that bound.
