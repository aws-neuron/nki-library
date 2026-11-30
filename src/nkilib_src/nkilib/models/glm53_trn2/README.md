# GLM-5.2 / GLM-5.3 decode gigakernel for Trn2

`giga_kernel/` holds one NKI kernel, `glm53_decode_giga_kernel`, that serves GLM-5.2 and GLM-5.3 decode on two
trn2.48xlarge nodes. The two models share the same architecture. One NEFF runs all 78 layers plus one MTP
speculative round (K = 7 drafts, greedy accept) over 128 LNC2 ranks, at up to 1M tokens of context per sequence.
The experts run on the checkpoint's own block-FP8 weights.

The design is in
[`giga_kernel/experimental/glm53/glm53_decode_giga_kernel_design_spec.md`](giga_kernel/experimental/glm53/glm53_decode_giga_kernel_design_spec.md).

## Variants

```python
from nkilib_src.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.glm53_decode_giga_kernel import (
    glm53_decode_giga_kernel,
)
```

| Variant | Selected by | Sequences (two nodes) | Sharding |
| --- | --- | ---: | --- |
| CP8 | `cp_degree=8` | 16 | One sequence per CP group of 8 ranks (two chips), one token row per rank. EP128, two experts per rank. |
| CP4 pair | `cp_degree=4`, `head_shard=2` | 32 | One sequence per chip (CP4), two token rows per rank. Each chip pair shares one query path, so a rank holds the same eighth of the query weights as at CP8. EP128, two experts per rank, compacted 256-row MoE pass. |

Both variants use `ep_size=128`, LNC2 and a one-row `block_table` (one sequence per CP group). They run o_proj
at TP16, and the dense layers and the shared expert at TP8.

Three trace-time arguments add variants of the same kernel:

- **`indexer_key_limit=N`: sequence buckets.** Every indexer layer scores only keys below position N. A bucket
  NEFF is exact for any round whose positions all stay below N. CP8 serves buckets at 8192, 20480, 40960 and
  98304 as well as the full 1M; the compile targets also build 262144 and 524288. A server runs each round on the smallest NEFF that covers every sequence, so each round
  is still one NEFF execution.
  - Same selection: a bucket NEFF selects the same top-2048 keys as the full NEFF.
  - Different tokens possible: its candidates merge in a different order, so greedy tokens can differ.
- **`enable_mtp=False`: one plain decode step.** It runs over a contiguous layer window (`num_layers`,
  `layer_offset`, `prev_gather_indices`). Teacher-forced equivalence uses this.
- **`emit_mtp_logits=True`.** The MTP round also returns the verify and draft logits and the draft hidden states.

With `mtp_forced_drafts` and `mtp_force_drafts = 1`, a round verifies the given tokens instead of its drafts.
A server uses this to prefill 8 prompt tokens per round on the served NEFF.

## Performance

These figures were measured on 2026-11-02:
- **Setup:** two trn2.48xlarge nodes, neuronx-cc 2.0.400704, Neuron runtime 2.x, with the runtime settings
  below.
- **Metric:** the rank-0 execute median per round. This is device time only and excludes host time.
- **1M arm:** one sequence at 1,048,000 tokens and the rest short. This is the round every rank pays once one
  sequence reaches 1M.
- **Decode arm:** 120 rounds of real greedy decode.

| NEFF | 1M arm, ms | Decode, ms | Projected OTPS (tok/s/user) | Projected tok/s per node |
| --- | ---: | ---: | ---: | ---: |
| CP8, full 1M | 63.90 | 64.11 | ~80.5 | ~644 |
| CP4 pair, full 1M | 90.57 | 85.84 | ~60.0 | ~960 |

OTPS is projected as acceptance length x 1000 / decode round ms. The acceptance lengths are 5.16 (CP8) and 5.15
(CP4), measured on GSM8K in thinking mode with greedy decoding on 2026-10-23. Throughput per node is OTPS times
the sequences per node.

The figures are rank-0 execute medians. They exclude host time and are not served end to end.

## Accuracy

- **This code against the measured kernel.** The kernel in this package was cut down from the optimized kernel
  the performance figures were first measured on. On two nodes it decodes token-identically to it: 16/16
  sequences at CP8 and 32/32 at the CP4 pair over 120 greedy rounds, at the same round times.
- **Teacher-forced equivalence.** This was measured on 2026-10-10 against the checkpoint, on a four-node CP8
  point of an earlier version of this kernel; the attention, MoE and MTP math is the same.
  - Data: 32 sequences of real text, 166,496 positions.
  - F is Hugging Face fp32 on the checkpoint's weights; Q is Hugging Face bf16. R is |device - F| / |Q - F|.
  - Result: R pooled stays at 1.02-1.10 from 1 to 78 layers, which is bf16-reference quality. The per-position
    tail comes from the FP8 latent cache.
  - Logits after 78 layers: top-1 agreement with F is 87.7% for the device and 87.9% for Q.
  - Two nodes: the 1- and 6-layer windows reproduced these figures to within 0.001, at both CP8 and the CP4
    pair, on an earlier version of the two-node kernel.
- **Fused indexer.** On the 1M windows the fused indexer's selected set differs from the stock merge's only at
  keys tied with the 2048th score, so decode streams can fork.
  - Agreement: teacher-forced over 96 rounds of real text at CP8, agreement with the stock path is 0.894,
    against twin-run floors of 0.965 and 0.970.
  - Next-token accuracy: 0.6029 for the stock path and 0.5983 fused.
- **GSM8K.** In thinking mode, accuracy is 0.90-0.94 across serves of the two-node NEFFs.

## Runtime settings

The measured figures used these settings:

| Setting | Required | Why |
| --- | --- | --- |
| `NEURON_RT_DBG_RDH_DOUBLE_BUF=1` | No; the measured figures used it | The MoE's collective destinations live for the whole kernel, so the compiler marks the attention's context AllToAll as safe to run without its handshake. The runtime skips that handshake only with this variable set, which takes about 0.7 ms off a 1M round. Outputs are the same either way. |
| `NEURON_RT_DISABLE_EXECUTION_BARRIER=1` | No | The first collective synchronizes the ranks anyway. Dropping the per-execution barrier saves about 1.5 ms a round. |
| `NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION=0` | No | A measurement setting of the serving runtime. |

## Inputs

The kernel validates every input's shape, dtype and replica group at trace time
(`glm53_decode_giga_kernel_validation.py`). Its docstring lists each tensor.

- **Experts.** The checkpoint's E4M3 payload as raw uint8, with its 128x128 block scales in fp32. Trn2's E4M3
  maximum is 240, so a block holding a larger value stores its payload halved and its scale doubled. This is
  exact except for odd subnormals: about 1e-4 of the weights move by 3e-6 at most. The kernel dequantizes each
  streamed tile on chip, payload x scale rounded to bf16, and runs the matmuls in bf16.
- **Latent cache.** 640-byte rows: the E4M3 latent at the static `kv_scale` plus the bf16 rope key, in 32-position
  blocks dealt round-robin over the CP group. The indexer key cache is dealt in the same blocks.
- **Large caches.** A latent cache larger than 4 GiB is split over the `kv_cache_hi*_all` stacks: one upper stack
  at CP8 1M, three at CP4 1M (`kv_cache_stack_starts`). They are aliased and returned after the round's outputs.

## Package layout and maintenance

`giga_kernel/` is self-contained, following the layout of `nkilib` itself: it imports nothing from the
surrounding library. The GLM kernels live in `core/attention/{mla_tkg,indexer_tkg}`, `core/mtp_*` and
`experimental/glm53/`, which holds the layer blocks (`attention_block` with its `attention_indexer` and
`attention_state`, `dense_block`, `moe_*`, `mtp_block`, `residual_stream`) and the entry point
(`glm53_decode_giga_kernel`, with its frozen contract in `glm53_decode_giga_kernel_config` and its trace-time
checks in `glm53_decode_giga_kernel_validation`).

Some files are copies of live `nkilib` modules, each cut down to the one configuration this kernel uses:

| Copy | Origin | Kept |
| --- | --- | --- |
| `core/mlp/` | `core/mlp` | The bf16 TKG path the dense layers run: RMSNorm, gate/up and down, both column-tiled, SBUF output |
| `core/utils/{allocator, interleave_copy, kernel_assert, kernel_helpers, tiled_range}` | `core/utils` | What the copies above use |
| `core/utils/torch_ref_wrapper.py`, `experimental/collectives/distributed_adapter.py` | the library modules of the same name | For the torch references |
| `experimental/glm53/moe_router.py` (`add_selection_bias`) | `experimental/deepseek_v32/deepseek_v3_router` | The selection bias, inlined |

The MLA and indexer kernels began as ports of the DeepSeek-V3.2 kernels in `experimental/deepseek_v32`, and the
MTP greedy tail as one of `experimental/gpt_oss_tail`. All three have since been rewritten for this model.

To port a fix from the live library into a copy:
1. `ruff format` all three sides first: the copy, the common ancestor and the new version.
2. Run `git merge-file <copy> <ancestor> <new>` per file. Formatting first keeps the conflicts down to real
   semantic overlap.

## Tests

The tests live in `test/integration/nkilib/models/glm53_trn2/`, mirroring this directory.

- **One node.** The kernel tests (`giga_kernel/core/...`) and the block tests (`giga_kernel/experimental/glm53/`)
  run on one trn2.48xlarge, against torch or NumPy references.
  - The block tests cover attention at CP4 and CP8 over 64 ranks, the dense layer, the block-FP8 expert and the
    MTP draft prologue.
  - The collective test framework installs its simulated process groups on the package's copy of
    `distributed_adapter` as well as the library's, so the vendored torch references run unchanged.
- **128 ranks, compile-only.** `test_glm53_decode_giga_kernel.py` builds zero inputs at the exact input shapes
  and compiles the ship targets: the CP8 and CP4 1M rounds, a CP8 bucket, and the 1- and 6-layer windows.
- **Two nodes.** Executing a NEFF across two nodes needs a multi-host harness, which is not part of this
  repository.
