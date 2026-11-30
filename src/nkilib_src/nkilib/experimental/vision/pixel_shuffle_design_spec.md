# pixel_shuffle and pixel_unshuffle: design note

`pixel_shuffle.py` computes `torch.nn.functional.pixel_shuffle` and `pixel_unshuffle` on a trn2 NeuronCore. Both
ops are a static permutation, so the kernels use fixed access patterns: no gathers, no index tensors, no arithmetic.
The output equals torch's bit for bit, including NaN payloads, signed zeros and subnormals.

## Layout

Both ops move the same data between two layouts of M = N C planes (leading dimensions fold into N):

- **Low-resolution side** `L [M, r^2, H, W]`: pixel_shuffle's input, pixel_unshuffle's output.
- **High-resolution side** `S [M, H, r, W, r]`, viewed `[M, H r, W r]`: `S[m, h, i, w, j] = L[m, i r + j, h, w]`.

A unit is one plane's block of G consecutive low-resolution rows, by a chunk of columns. One partition of a tile
holds a unit on both sides:

- `low [r^2, G, Wc]`: r^2 runs of G whole rows in HBM (G rows of one channel are consecutive), one DMA per group.
- `high [G, r, Wc r]`: G r consecutive output rows, one contiguous run when the chunk is the whole width.

Between the two DMAs, on-chip copies interleave the channels. Each copy writes its destination with the longer
contiguous runs:

- **pixel_shuffle:** r copies, one per high-side sub-row i, reading channels i r .. i r + r - 1 through a permuted
  view (channel innermost) so that their columns land at `w r + j`.
- **pixel_unshuffle:** r^2 copies, one per channel, each writing a contiguous low-side plane and reading the high
  side at stride r. The other direction (r copies writing the low side through the permuted view) measured 1.4x
  slower for bf16: (1,3,640,640) x2 took 0.039 against 0.028 ms. For the shuffles the two directions are within 2%.

The copies are cut into at least 6 pieces and each piece goes to whichever of the Vector and Scalar Engines finishes
it first; GpSimd stays idle. All three engines copy bit-exactly (measured for
fp32, fp16 and bf16 special values).

Tiles stack 128 units in one of two layouts, whichever needs fewer DMAs, as in interpolate:

- **Block-major:** planes on partitions, one DMA per row block.
- **Plane-major:** the blocks of a few planes on partitions, one DMA per plane.

Block-major tiles use hardware-DGE descriptors and plane-major tiles use static ones. With LNC=2 the two programs
take halves of the steps.

## Blocking

The planner picks the chunk width and G by a rule fitted to device profiles of 30 blockings of four calls:

- **Column chunk:** whole rows while one row block fits two buffer sets in SBUF, else halvings.
- **G:** the fewest rows that make each low-side DMA run at least 2 KiB. Below that, the DMA cost per byte rises:
  unshuffle (1,64,256,256) x2 took 0.257 ms with 512-byte runs and 0.114 ms with 2 KiB runs.
- **Steps:** G is reduced to keep at least 8 steps per program, or all the steps G = 1 gives if fewer, so that
  loads, copies and stores overlap and no program sits idle. Fewer steps outweigh shorter runs: shuffle
  (1,256,180,320) x2 took 0.32 ms with 90 steps and 0.67 ms with 6.

Measured and dropped: splitting each group's DMA into 2-8 DMAs over partition ranges was 5-110% slower.

## Backward

The backward of pixel_shuffle is pixel_unshuffle of the gradient, and the reverse. `pixel_shuffle_neuron` and
`pixel_unshuffle_neuron` wrap each kernel in an autograd function whose backward is the other kernel. Both were
checked bit for bit against torch on the 8 benchmark calls at LNC 1 and 2.

## Performance

Two floors, both measured on trn2 as device time with the best of several DMA splits and buffer counts:

- **Copy floor:** an HBM-to-HBM copy of the call's bytes. No layout change can beat it by much.
- **Round-trip floor:** an HBM-to-SBUF-to-HBM copy of the same bytes, in whole contiguous runs. This is the least
  time for any kernel that stages data in SBUF, as this one does. At LNC=1 it is 1.08-1.47x the copy floor; at
  LNC=2 the two programs' queues hide the difference and the floors are within 10%.

Device time (neuron-profile), ms. Default is torch-neuronx's lowering under `torch.compile(backend="neuron")`.

LNC=1:

| Call | fp32 default | fp32 kernel | Speedup | / round trip | bf16 default | bf16 kernel | Speedup | / round trip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shuffle x2 (1,256,180,320) | 0.469 | 0.335 | 1.40x | 1.14 | 0.249 | 0.186 | 1.33x | 1.19 |
| shuffle x2 (1,12,540,960) | 0.320 | 0.140 | 2.29x | 1.04 | 0.086 | 0.077 | 1.12x | 1.01 |
| shuffle x3 (1,27,360,640) | 0.324 | 0.143 | 2.27x | 1.06 | 0.099 | 0.082 | 1.21x | 1.08 |
| shuffle x4 (1,64,64,64) | 0.052 | 0.025 | 2.08x | 1.04 | 0.097 | 0.022 | 4.41x | 1.04 |
| unshuffle x2 (1,3,640,640) | 0.107 | 0.042 | 2.58x | 1.02 | 0.038 | 0.031 | 1.21x | 1.03 |
| unshuffle x2 (1,16,128,128) | 0.030 | 0.023 | 1.32x | 0.95 | 0.036 | 0.021 | 1.73x | 1.00 |
| unshuffle x4 (8,3,224,224) | 0.571 | 0.052 | 10.99x | 1.29 | 0.179 | 0.059 | 3.06x | 1.91 |
| unshuffle x2 (1,64,256,256) | 0.254 | 0.117 | 2.16x | 1.22 | 0.224 | 0.075 | 3.00x | 1.30 |

LNC=2:

| Call | fp32 default | fp32 kernel | Speedup | / round trip | bf16 default | bf16 kernel | Speedup | / round trip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shuffle x2 (1,256,180,320) | 0.276 | 0.220 | 1.25x | 1.12 | 0.162 | 0.126 | 1.29x | 1.13 |
| shuffle x2 (1,12,540,960) | 0.211 | 0.100 | 2.11x | 1.05 | 0.066 | 0.060 | 1.10x | 1.02 |
| shuffle x3 (1,27,360,640) | 0.212 | 0.105 | 2.03x | 1.10 | 0.071 | 0.062 | 1.14x | 1.06 |
| shuffle x4 (1,64,64,64) | 0.045 | 0.025 | 1.81x | 0.99 | 0.066 | 0.024 | 2.72x | 1.04 |
| unshuffle x2 (1,3,640,640) | 0.077 | 0.033 | 2.30x | 0.93 | 0.038 | 0.028 | 1.36x | 0.98 |
| unshuffle x2 (1,16,128,128) | 0.030 | 0.024 | 1.23x | 0.98 | 0.038 | 0.023 | 1.68x | 0.98 |
| unshuffle x4 (8,3,224,224) | 0.301 | 0.043 | 7.01x | 1.17 | 0.108 | 0.060 | 1.79x | 2.13 |
| unshuffle x2 (1,64,256,256) | 0.168 | 0.086 | 1.95x | 1.20 | 0.143 | 0.052 | 2.74x | 1.13 |

24 of the 32 configurations are within 1.15x of the round-trip floor. Ratios below 1.0 are the small calls, where
the floor kernel's fixed DMA costs dominate.

**Why the default is slow on some calls and close on others.** The default lowering moves every byte through
software-DGE DMAs whose descriptors GpSimd builds (118 MB for the first call), and on several fp32 calls it also
runs the Tensor Engine, up to 93% busy. Where it does that, the kernel wins 2-11x. On the bf16 1080p shuffles and
the 640 x 640 unshuffle the default is already within 1.5-1.8x of the copy floor, so there is little to win.

**The outliers.**

- **unshuffle x4 (8,3,224,224), bf16: 1.9-2.1x the round-trip floor.** Its rows are 56 elements, so a low-side DMA
  run at G = 1 is 112 bytes, 16 of them per partition. Longer runs need more rows per partition, and with only
  24 planes that leaves 2 steps, too few to overlap loads, copies and stores. The best blocking in the sweep (G = 4-8)
  reached 1.56x; the planner's choice is 1.9-2.1x. The fp32 call, whose runs are twice as long, is at 1.17-1.29x.
- **unshuffle x2 (1,64,256,256): 1.13-1.30x.** It is DMA bound with 2 KiB runs; the best swept blocking reached
  1.12-1.29x, at most 7% faster than the planner's choice.

**Measured and dropped** (sweep of 11 blockings x 32 configurations):

- **A time model of the blocking.** Fitted to the 300 sweep points it had 30-43% rms error, and its picks averaged
  1.29-1.39x the round-trip floor, against 1.135x for the run-length rule.
- **Per-dtype run thresholds** (512 B to 4 KiB) and step minimums of 4 or 16: all within 1% of the rule, or worse.
- **Filling partially used tiles with fewer rows:** neutral (1.139x against 1.135x).
- **Splitting each group's DMA** into 2-8 DMAs over partition ranges: 5-110% slower.

The best blocking per configuration, chosen after the fact, averages 1.082x of the round-trip floor, so the rule is
within 5% of what this design can reach on these calls.

## Limits

- trn2 only; fp32, bf16 and fp16; factors 1 to 64; fewer than 2^31 elements; at most 2048 unrolled steps per program.
