# KV-Parallel Segmented Prefill (Interleaved KV Walk) - Design Spec

## Overview

`attention_kv_parallel_segmented_cte` runs causal prefill attention when the KV cache is split across a
KV-parallel group of G ranks. Each rank holds a shard of every sequence's KV cache, attends all Q heads over
its own shard, and the ranks then exchange their partial outputs and softmax statistics and merge them with an
online-softmax rescale.

With `allow_kvp_walk=True` (off by default), interleaved KV (rank r holds the global KV blocks r, r + G, r + 2G,
...) and no sliding window, the kernel runs one **walk** over all Q rows of the call. There is no unrolled loop over seg_size Q chunks: the Q rows are
covered by a rolled loop over superchunks, every bound is computed on device from `kvp_q_offset` and
`kvp_rank_id`, and the traced program is bounded (at most four attention passes per head) whatever the Q
length or the offset. Other shapes take the **chunked path** (one segmented-attention call per seg_size Q
chunk), described at the end. With `allow_kvp_walk=False` every call takes the chunked path and compiles to the
program it had before the walk.

Files:

| File | Role |
|---|---|
| `attention_kv_parallel_segmented_cte.py` | Driver: Q all-gather, routing, exchange buffers, merge |
| `attention_kv_parallel_plan.py` | Trace-time plan (plain Python): routing, superchunk size, band constants, SBUF estimate |
| `attention_kv_parallel_walk.py` | The walk: superchunk and head loops, passes, finalize |
| `attention_kv_parallel_exchange.py` | all_to_all of partials and stats, batched merge |

Notation: S = Q rows of the call (after the all-gather), D = head_dim, bs = block_size, seg = seg_size,
Lkv = local KV length of a rank (`num_blocks * bs`), H = heads per NeuronCore, K tile = 512 keys, Q group =
128 rows. A model config written (tp, dcp) is a tensor-parallel degree and a KV-parallel degree G = dcp, as in
the model-config test.

## Loop Structure and the Fixed Body

The Q rows are processed in **superchunks** of R rows. Because blocks are dealt round robin, R = G x seg rows
bring exactly seg new keys onto each rank, so each superchunk has one diagonal band that needs a mask. The keys
below the band are visible to every row of the superchunk except at most one K tile just below it, which the
masked junction pass covers.

```
setup: load kvp_q_offset, kvp_rank_id into registers
for sc in fori_loop(S / R):            # rolled; static when S / R == 1 or in the resident window
    frontier T, band start, trip counts a, b, j = register arithmetic on kvp_q_offset, kvp_rank_id, sc
    gather band K/V: B_t K tiles ending at T     # once per superchunk, shared by all heads
    mask bounds of the band (and of the junction)
    for h in fori_loop(H):             # rolled when H > 1
        band pass                         B_t K tiles, masked     -> seeds the softmax state
        for t in fori_loop(a): gather + main pass      seg / 512 K tiles, no mask
        for t in fori_loop(b): gather + tail pass      seg / 1024 K tiles, no mask (b is 0 or 1)
        for t in fori_loop(j): gather + junction pass  1 K tile, masked
        stage the next (superchunk, head)'s Q
        finalize: normalize into one SBUF block; two DMAs of the partial (one per exchange half),
                  four DMAs of -max and 1 / sum
exchange in two halves (all_to_all), merge each half
```

Fixed at trace time (`plan_kvp_walk`, `attention_kv_parallel_plan.py`):

- **Superchunk rows** R = min(S, G x seg), halved while the fp32 output accumulator of one superchunk would exceed
  64 KiB per partition (R / 128 x D x 4 B). At D = 128 this caps R at 16384 rows (128 Q groups); at D = 64 at
  32768.
- **Band tiles** B_t = ceil(R / G / 512): the band covers the R / G keys a superchunk adds on each rank.
- **Deep trip sizes**: a main trip is seg keys, a tail trip seg / 2 keys, a junction trip one K tile. Only the
  loops that some valid offset can reach for this cache length are emitted (`emit_main`, `emit_tail`,
  `emit_junction`).
- **Band constants** `kvp_skip_adj` and `kvp_vis_adj`: shape constants, the same on every rank and for every
  offset, that let the inner kernel skip hidden band tiles and drop the mask on fully visible ones (proof in the
  `KvpWalkPlan` docstring).

Runtime: the frontier, the band start, the trip counts a, b and j, the block-table offsets and the mask bounds.

**The traced body is at most four attention passes per head** (band, main, tail, junction) and four gathers
(the band's once per superchunk, one in each deep trip body), each traced once inside its loop, plus the Q
stage, the finalize and the stats writes. More Q rows only add superchunk trips; once all three deep loops are
emitted, a longer prior only adds main trips. The **resident window** (no prior, the cache holds exactly the
call's keys, and exactly two superchunks) is the one static case: the whole local KV cache stays in SBUF, there
are no deep loops, and the two superchunks are traced statically (superchunk 0 runs the band pass, superchunk 1
the band pass and one static pass over superchunk 0's keys), three passes in total.

Plan of the model configs in the test file (trn2 and trn3 give the same plan; seg = 4096 and bs = 16 in all of
them; H = heads/rank x G / 2 at LNC2):

| Model config (G, heads/rank, S, D) | prior | R | S / R | B_t | deep trips (tiles: main / tail / junction) | resident window |
|---|---|---|---|---|---|---|
| llama3_1b (2, 2, 8192, 64) | 0 | 8192 | 1 | 8 | none | no |
| llama3_1b (2, 2, 8192, 64) | 4096 | 8192 | 1 | 8 | - / 4 / 1 | no |
| llama3_1b (4, 1, 16384, 64) | 0 | 16384 | 1 | 8 | none | no |
| qwen3_235b_moe (2, 2, 8192, 128) | 0 | 8192 | 1 | 8 | none | no |
| qwen3_235b_moe (2, 2, 8192, 128) | 60K or 124K | 8192 | 1 | 8 | 8 / 4 / 1 | no |
| qwen3_235b_moe (4, 1, 16384, 128) | 28K or 60K | 16384 | 1 | 8 | 8 / 4 / 1 | no |

Longer Q runs more superchunks. With 8192 Q rows per rank (not in the test file; the walk's programs for them were
compiled and run on trn2): qwen3_235b_moe (2, 2, 16384, 128) has R 8192 and two superchunks, and
(4, 1 or 4, 32768, 128) has R 16384 and two superchunks, where the no-prior cache takes the resident window (no deep
loops; one static 8-tile pass in superchunk 1).

## Memory

### SBUF (per partition)

Budget: the usable SBUF per partition minus an 8 KiB compiler reserve, 204,792 B on trn2 and 237,560 B on trn3
(`_SBUF_BUDGET` in the plan, `_sbuf_scratch_budget()` in `attention_cte.py`).

Resident for the whole call (`kvp_walk`, `attention_kv_parallel_walk.py`), as the plan's estimate counts them:

| Buffer | Bytes per partition | qwen3_235b_moe (4, 1, 16384, 128), R 16384 |
|---|---|---|
| fp32 output accumulator | R / 128 x D x 4 | 65,536 |
| running max, running sum, 1 / sum (fp32) | 3 x R / 128 x 4 | 1,536 |
| mask bound vectors (fp32 per row) | 3 x R / 128 x 4 | 1,536 |
| band K/V | B_t x 512 x 2 x ceil(D / 128) + B_t x 512 x 2 x D / 128 | 16,384 |
| deep K/V (widest emitted deep trip) | same formula with that trip's tiles | 16,384 |
| int32 scalars and KV dequantization scales | under 2 KiB (2 KiB reserved) | 2,048 |

Above the resident buffers sits one scratch region, reused in turn by each pass (QK scores, exp tiles, Q tile,
PV staging), each deep trip's gather and the finalize block (R / 128 x D in the output dtype, 32 KiB for bf16 at
R 16384, D 128): each of them sets the allocator back to the same scratch address first. The plan counts the
widest pass, using the scratch measured at D = 128 with 128 Q groups: 49,300 B for passes of up to 4 K tiles
and 82,132 B for 8 K tiles.

Estimate against the measured high-water of the walk's allocator (compile-only; every model config of the KVP
test file, one value per config, the larger of its two cores):

| Model config | prior | estimate (B) | peak trn2 (B) | peak trn3 (B) | headroom trn2 | headroom trn3 |
|---|---|---|---|---|---|---|
| llama3_1b (2, 2, 8192, 64) | 0 | 114,388 | 101,632 | 101,888 | 100.7 KiB | 132.5 KiB |
| llama3_1b (2, 2, 8192, 64) | 4096 | 120,532 | 108,288 | 108,544 | 94.2 KiB | 126.0 KiB |
| llama3_1b (4, 1, 16384, 64) | 0 | 132,308 | 119,040 | 119,552 | 83.7 KiB | 115.2 KiB |
| qwen3_235b_moe (2, 2, 8192, 128) | 0 | 134,868 | 124,160 | 124,416 | 78.7 KiB | 110.5 KiB |
| qwen3_235b_moe (2, 2, 8192, 128) | 60K or 124K | 151,252 | 149,248 | 149,504 | 54.2 KiB | 86.0 KiB |
| qwen3_235b_moe (4, 1, 16384, 128) | 28K or 60K | 185,556 | 183,552 | 184,064 | 20.7 KiB | 52.2 KiB |

Over all 109 walk tests of the test file on trn2 (212 traced walk calls) the estimate is 2,004 to 13,268 B above
the measured peak, and on the 11 model configs on trn3 1,492 to 12,756 B above it; it is never below. The
(4, 1 or 4, 32768, 128) shapes above peak at 182,528 B (resident window) and 183,552 B on trn2. On trn3
B1 with the Vector Engine exp enabled the walk keeps one more fp32 per-row vector (`mm1_running_max_pos`, 256 to
512 B here), which the estimate's margin covers.

The largest single buffer is the output accumulator, which is why it caps R: keeping the state for all S rows
resident (one head's fp32 output for 32768 rows at D = 128 is 128 KiB per partition) does not fit next to the
K/V and the pass scratch, so the state is resident per superchunk and written once per (superchunk, head).

### PSUM

The passes use the inner attention kernel's PSUM tiles, as any `attention_cte` call does. The walk's merge reads
the stats one token per partition and adds no PSUM tiles for them; with `tp_out` it adds two output-transpose
tiles.

### HBM

Per rank, shared by both cores at LNC2 (private at LNC1); the collectives read and write these:

| Buffer | Elements | dtype |
|---|---|---|
| `q_src`, this rank's Q heads | heads/rank x S x D | q.dtype |
| `q_full`, all-gathered Q | G x heads/rank x S x D | q.dtype |
| `kvp_partial_{0,1}`, normalized partials in two halves | 2 x G x heads/rank x S / 2 x D | q.dtype |
| receive buffers of the two all_to_all parts | 2 x G x heads/rank x S / 2 x D | q.dtype |
| -max and 1 / sum, sent and received | 8 x G x heads/rank x S | fp32 |

Per core (private): the staged Q of one (superchunk, head), R x D in q.dtype, the padded block table (one int32
per local block, plus padding), and a few int32 scalars.

Measured static HBM per rank from the compiled programs (trn2, LNC2, 8192 Q rows per rank): qwen3_235b_moe (4, 4, 32768, 128) 368 MiB
(424 MiB of shared buffers, placed with core 0's private buffers in a 364 MiB pool where lifetimes allow, plus
4 MiB on core 1); (4, 1, 32768, 128) 98 MiB; (2, 2, 16384, 128) 44.8 MiB. The Q, partial and receive buffers grow
with G x heads/rank x S x D, the stats with G x heads/rank x S, and only the padded block table with the prior.

## SBUF Accounting

All walk buffers come from one `ModularAllocator` (a bump allocator with explicit address control):

1. The resident buffers are allocated first, at static addresses. The block-table padding uses a temporary SBUF
   tile (one int32 per local block) after the scalars and releases it before the softmax state and K/V buffers
   are allocated.
2. Each superchunk sets the allocator back to the same address before its band gather and mask setup, and each
   pass, deep trip gather and finalize sets it back to the same scratch address before allocating. The peak is
   therefore the resident buffers plus the largest of: the widest pass's scratch, a gather's scratch, the
   finalize block.
3. Two checks:
   - **Before the walk is traced** (after the Q all-gather), `plan_kvp_walk` computes `_sbuf_estimate` (resident
     buffers plus the measured scratch of the widest pass) and sends the call to the chunked path if it exceeds
     the platform budget. Passes wider than 8 K tiles also go to the chunked path, because the scratch figure is
     measured only up to 8.
   - **After the walk is traced**, `_PeakAllocator` holds the highest address reached by the walk's allocator,
     and a `kernel_assert` fails the trace if it exceeds `_sbuf_scratch_budget()`. On trn2 and trn3 this is the
     same budget the plan uses. The Q-tile load inside a pass draws its staging tile (only for non-bf16 Q or
     single-group loads) from its own allocator above the pass's address, which this high-water does not see.
4. The estimate assumes 2-byte Q and K/V (bf16, fp16, or packed FP8 K/V, which is smaller). Both cores of a rank
   take the same trips, so the LNC degree does not change it.
5. The merge runs after the walk and allocates its SBUF with its own allocator from address 0
   (`_merge_batched`); it is not part of the walk's estimate or high-water.

## Assumptions

The walk runs when all of these hold (`plan_kvp_walk` and the driver); otherwise the call takes the chunked path:

- `allow_kvp_walk=True` (the default is False), interleaved KV (`kvp_group_size == group_size`), no sliding window.
- head_dim at most 128.
- G and bs powers of two, bs dividing 512; seg 512 times a power of two.
- All heads of a core read the same KV head.
- The cache holds at least S keys across the group (G x Lkv >= S), and covers every key the last row sees
  (`N_r(kvp_q_offset + S) <= Lkv`, a precondition of every path).
- R divides S and is a multiple of G x bs and of 256 (each half of a superchunk goes to one exchange part in
  whole Q groups).
- No pass wider than 8 K tiles (B_t <= 8, and seg <= 4096 whenever a main trip can occur), and the SBUF
  estimate within the budget.
- The exchange's batched merge supports the shape (`kvp_exchange_supported(..., "native")`): S a multiple of
  256, G at most 128 and G x D at most 8192 (G at most 64 at D = 128), head_dim at most 128 with `tp_out`, and a
  bf16, fp16 or fp32 output.

Not routed: the plan has no dtype input, so a call whose Q or K/V is wider than 2 bytes is planned with the
2-byte estimate and relies on the walk's high-water assert.

The walk reads neither `global_q_offset`, `apc_mode` nor `valid_num_prior_tokens`: the visible keys of each row
follow from `kvp_q_offset` and `kvp_rank_id` alone, so an APC call traces the same device code as its non-APC
twin.

## Scaling

**Q length.** S only sets the trip count of the rolled superchunk loop, so SBUF and the traced attention body
stay bounded as S grows; the limits are HBM (linear in S) and run time. The superchunk is capped at R <= 16384
rows at D = 128 (32768 at D = 64) by the 64 KiB output accumulator, and at R <= G x seg.

Plan outputs for larger shapes (not compiled; bs 16, seg 4096, LNC2; same on trn2 and trn3):

| G, heads/rank, S, D | prior | R | S / R | B_t | estimate (B) |
|---|---|---|---|---|---|
| 4, 4, 65536, 128 | 0 | 16384 | 4 | 8 | 185,556 |
| 4, 4, 131072, 128 | 0 or 256K | 16384 | 8 | 8 | 185,556 |
| 8, 8, 65536, 128 | 0 or 16K | 16384 | 4 | 4 | 177,364 |
| 16, 16, 131072, 128 | 0 or 64K | 16384 | 8 | 2 | 173,268 |
| 8, 1, 131072, 64 | 0 | 32768 | 4 | 8 | 180,436 |

Compiled (trn2, compile-only, LNC2): the qwen3_235b_moe (tp, dcp) = (32, 8) and (64, 16) shardings, which the
model-config test leaves out of its hardware runs:

| G, heads/rank, S, D | prior | S / R | B_t | estimate (B) | measured peak (B) | compile (s) | of which trace (s) |
|---|---|---|---|---|---|---|---|
| 8, 2, 65536, 128 | 0 | 4 | 4 | 177,364 | 174,336 | 63.8 | 53.0 |
| 8, 2, 65536, 128 | 8192 | 4 | 4 | 177,364 | 175,360 | 73.8 | 61.8 |
| 16, 1, 131072, 128 | 0 | 8 | 2 | 173,268 | 171,264 | 89.4 | 61.9 |
| 16, 1, 131072, 128 | 8192 | 8 | 2 | 173,268 | 171,264 | 89.6 | 61.8 |

From 64K to 128K Q rows the trace time stays near 62 s. Compile time grows (64 to 90 s, against 51 to 75 s for
the 32K configs), mostly outside the walk: the merge after the exchange is a static loop over (head, tile)
steps whose length grows with S.

**Prior length.** Once all three deep loops are emitted, a longer prior only adds main trips (seg keys each,
rolled) and grows the padded block table; SBUF and the traced body do not change.

**Trace time.** For a given (G, H, D, R) and set of emitted deep loops, the walk's trace does not grow with S or
the prior: one traced superchunk body with at most four passes, against one traced chunk per seg_size Q rows on
the chunked path.

## Chunked Path

Shapes outside the assumptions (contiguous KV, sliding windows, head_dim above 128, passes wider than 8 K tiles,
shapes the batched merge does not take) and every call without `allow_kvp_walk=True` run one
`attention_segmented_cte` call per seg_size Q chunk, with the per-chunk visible-key plan from `global_q_offset` and
`valid_num_prior_tokens`. What the chunk calls and the exchange use depends on the flag:

| | `allow_kvp_walk=False` (as before the walk) | `allow_kvp_walk=True` |
|---|---|---|
| Paged K/V load | one DMA per block | the walk's indirect gather (bf16 or fp16, block size below 128) |
| Interleaved-KV mask | K-threshold pattern | range_select on local key indices (G and block size powers of two) |
| Q chunk copy, stats write | one DMA each | one DMA per head on two queues; stats transposed on chip, then one contiguous write |
| Partials sent | fp32, one all_to_all of three tensors | q.dtype, one all_to_all with the stats |
| Merge | one 128-row tile at a time | batched (per tile where the batched merge does not take the shape) |

`attention_segmented_cte` takes this as `kvp_fast_paths`. The head loop inside each chunk is
unrolled, so the chunked path's trace time grows with the number of Q chunks and with the heads per core.
The walk's loops are always rolled.
