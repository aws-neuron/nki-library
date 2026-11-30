# upsample_conv2d: design note

`upsample_conv2d.py` computes `F.conv2d(F.interpolate(x, scale_factor=2, mode="nearest"), weight, bias, padding=1)`
for a 3 x 3 kernel on a trn2 NeuronCore: the upsampler of U-Net and VAE decoders (for example diffusers'
`Upsample2D` with a convolution). Nearest and nearest-exact interpolation are the same at scale 2. The kernel never
builds the upsampled input, and it does 2.25x fewer multiply-adds than the convolution of the upsampled input.

## Folding

Output row `2 i + py` of the convolution reads the upsampled rows `2 i + py - 1 .. 2 i + py + 1`. These are only
two distinct low-resolution rows, `i + py + u - 1` for `u` in {0, 1}:

| Phase `py` | Kernel rows on `u = 0` | Kernel rows on `u = 1` |
|---|---|---|
| 0 | 0 | 1, 2 |
| 1 | 0, 1 | 2 |

The same holds for columns. So each of the four output phases `(py, px)`, the output pixels `(2 i + py, 2 j + px)`,
is a 2 x 2 convolution of the zero-padded low-resolution input `xp [C_in, H + 2, W + 2]`, with each of its 4 taps
`(u, v)` the sum of 1, 2 or 4 kernel taps:

```
out[co, 2 i + py, 2 j + px] = b[co] + sum over u, v, ci of wf[py, px, u, v][co, ci] xp[ci, i + py + u, j + px + v]
wf[py, px, u, v] = sum of w[:, :, kh, kw] over kh in FOLD_ROWS[py][u] and kw in FOLD_ROWS[px][v]
```

That is 16 folded taps on H W pixels per phase instead of 9 taps on 4 H W pixels: 2.25x fewer multiply-adds. Zero
padding of the upsampled input is zero padding of the low-resolution input, so the edges need no special case.

**Weights.** The kernel takes `weight [C_out, C_in, 3, 3]` in `torch.nn.Conv2d`'s layout and folds it on chip. Each
chunk of 128 output by 128 input channels is one contiguous DMA (output channels on the partitions). The Tensor
Engine transposes its 9 taps into PSUM, and the Scalar Engine copies them to fp32 in SBUF (a Vector Engine add reads
at most one PSUM operand). The Vector Engine sums the column pairs `kw 0 + 1` and `kw 1 + 2` of each kernel row,
and each folded tap is a copy of one of these or the sum of two. A folded tap is so at most 4 weights summed in
fp32 and rounded to the input dtype once.

## Layout

The input streams in bands of low-resolution rows. Per band and 128 input channels, one DMA of whole rows writes the
rows `i0 - 1 .. i1` into a buffer `[128, rows + 2, W + 2]` whose two halo columns are zeroed once. The halo rows at
the image's top and bottom are zeroed as well.

A PSUM group is a block of whole padded rows that fits one bank, `512 // (W + 2)` rows (for `W` up to 510), or a
segment of at most 512 columns of one row (for wider rows). Per group, output channel tile and phase, the 4 folded
taps times the input channel tiles accumulate in one fp32 PSUM bank. Each is a flat-shift matmul: the folded tap
`[C_in tile, C_out tile]` is stationary, and the moving operand is the band read flat from offset
`(row + py + u) (W + 2) + px + v`. PSUM column `r (W + 2) + j` is then output pixel `(row + r, j)` of the phase for
`j < W`; the other two columns of each padded row are not read.

One Scalar Engine instruction per group and phase evacuates the bank. It adds the bias, rounds to the output dtype
and writes the phase's pixels into the output band at stride 2 in rows and columns. Each output band then leaves
as one DMA of whole output rows per 128 output channels.

The Tensor Engine does the matmuls and the weight transposes, the Scalar Engine the evacuations and the fold's
copies, the Vector Engine the fold's sums. GpSimd stays idle, and every DMA has hardware-DGE descriptors. The kernel
runs as one program on one NeuronCore (LNC=1) and asserts it.

## Blocking

- **Output channel blocks:** the folded weights of all output channel tiles stay resident while they take at most
  half of the planned SBUF (85% of the partition). Otherwise the output channels are split into blocks of whole
  128-channel tiles, and each block reloads the input bands.
- **Band rows:** whole PSUM groups, split evenly into the fewest bands per image that fit SBUF and give the call at
  least 8 bands, so that a band loads and an output band stores while another computes. Two band buffers and two
  output band buffers rotate.

## Accuracy

The matmuls accumulate in fp32. For 16-bit inputs, the only rounding beyond the default lowering's is that of each
folded weight, once. On the benchmark calls below the largest error relative to the largest output was 3.2e-3 to
3.7e-3 for bf16, against 3.1e-3 to 3.4e-3 for the default lowering (the output's own rounding dominates both), and
2.0e-7 to 3.8e-7 for fp32.

## Performance

Device time (neuron-profile), ms, LNC=1, bf16. Default is the two ops under `torch.compile(backend="neuron")` in
torch-neuronx 2.14.3. "Static nearest" is the same with a lowering that turns the integer up-scale into a broadcast
instead of a gather. "nkilib interpolate" is `experimental.vision.interpolate` followed by the compiler's
convolution. "Conv alone" is the compiler's convolution of an input upsampled beforehand: no two-op path can be
faster than it.

| Call | Default | Static nearest | nkilib interpolate | Conv alone | Kernel | vs conv alone |
|---|---:|---:|---:|---:|---:|---:|
| video VAE (4,192,60,96) -> 96 | 9.920 | 0.768 | 0.849 | 0.754 | 0.379 | 1.99x |
| video VAE (4,384,30,48) -> 192 | 9.459 | 0.572 | 0.621 | 0.575 | 0.282 | 2.04x |
| image VAE (1,512,64,64) -> 512 | 7.473 | 1.074 | 1.132 | 1.075 | 0.516 | 2.08x |
| image VAE (1,512,128,128) -> 512 | 399.667 | 4.359 | 4.283 | 4.077 | 1.858 | 2.19x |
| image VAE (1,256,256,256) -> 256 | 106.022 | 4.617 | 4.459 | 4.057 | 1.848 | 2.20x |
| U-Net (2,1280,16,16) -> 1280 | 15.404 | 1.127 | 1.201 | 1.140 | 0.706 | 1.61x |
| U-Net (2,640,32,32) -> 640 | 15.808 | 0.874 | 0.914 | 0.886 | 0.479 | 1.85x |

fp32, the same calls:

| Call | nkilib interpolate | Conv alone | Kernel | vs conv alone |
|---|---:|---:|---:|---:|
| video VAE (4,192,60,96) -> 96 | 3.286 | 3.062 | 1.311 | 2.34x |
| video VAE (4,384,30,48) -> 192 | 2.336 | 2.227 | 1.002 | 2.22x |
| image VAE (1,512,64,64) -> 512 | 4.263 | 4.186 | 1.890 | 2.21x |
| image VAE (1,512,128,128) -> 512 | 17.106 | 16.789 | 7.172 | 2.34x |
| image VAE (1,256,256,256) -> 256 | 16.801 | 15.853 | 7.113 | 2.23x |
| U-Net (2,1280,16,16) -> 1280 | 3.961 | 3.912 | 1.781 | 2.20x |
| U-Net (2,640,32,32) -> 640 | 3.367 | 3.295 | 1.608 | 2.05x |

**Why the kernel is about 2x faster than the convolution alone.** Both keep the Tensor Engine busy: the kernel 86-98%
of the time in bf16 and 95-100% in fp32, the convolution alone 91-99% and 93-100% (except on the first U-Net call).
The kernel's matmuls do 2.25x fewer multiply-adds, plus 2 junk columns per padded row (about 3% at a width of 64).
The default lowering's nearest upsample is a gather, which is what makes the default 7.5-400 ms.

**The first U-Net call in bf16, 1.61x.** Its weights are 29 MB for an image of 2 x 16 x 16 pixels, and folding
them (100 chunks) keeps the Scalar and Vector Engines 61% and 44% busy. The Tensor Engine is busy 75% of the time,
as for the convolution alone. In fp32 the matmuls take 4x longer and hide the fold: 2.20x.

## Limits

- trn2 only; fp32, bf16 and fp16; the weight in the input's dtype, the bias in any of the three.
- 3 x 3 kernels with padding 1, stride 1 and no dilation or groups, after a nearest 2x upsample.
- Any N, C_in, C_out and H; W up to 16383; fewer than 2^31 input and output elements; at most 2^17 unrolled
  matmuls; the planned buffers must fit SBUF (`upsample_conv2d_supported` checks all of these on the host).
- No backward: `upsample_conv2d_neuron` runs torch's ops for a call that needs a gradient.
