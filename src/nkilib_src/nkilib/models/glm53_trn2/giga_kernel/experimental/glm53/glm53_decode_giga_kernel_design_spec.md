# GLM5.3 decode gigakernel: design

`glm53_decode_giga_kernel` (`glm53_decode_giga_kernel.py`) runs one decode call of GLM-5.2 / GLM-5.3 on two
Trn2 nodes as one NEFF. With `enable_mtp=True` it covers a full speculative round: the layer-78 MTP draft
chain proposes 7 tokens, the 78-layer trunk verifies them along with the committed token, and the greedy
head accepts a prefix. Without `enable_mtp` it is one plain decode step over a contiguous layer window,
which is what teacher-forced equivalence runs use.

This document describes the code as it is. The model README (`../../../README.md`) covers measured
performance, accuracy and how to run it.

## Launch

- **World.** 128 logical ranks on two trn2.48xlarge nodes, at LNC2. Each rank is one two-program SPMD launch
  (`nl.num_programs() == 2`), and each node holds 64 ranks. EP spans the world, so `ep_size` is always 128.
  The kernel asserts all of this, along with Trn2 (NeuronCore-v3); the latent cache is Trn2 E4M3.
- **Two points.** `cp_degree` selects one of two layouts.

  | | CP8 | CP4 pair |
  | --- | --- | --- |
  | Sequences | 16 (8 per node) | 32 (16 per node) |
  | CP group | 8 ranks, two chips | 4 ranks, one chip |
  | Token rows per rank (`T_shard`) | 1 | 2 |
  | Query group (`token_replica_group`) | the CP group | the chip pair: 2 CP groups, `head_shard = 2` |
  | Key group | the CP group, `key_size = 8` | the CP group, `key_size = 4` |
  | MoE rows per round | 128 | 256 |

- **Rows.** A round verifies 8 rows per sequence: the committed token and the 7 drafts. A sequence's 8 rows
  gather to every rank of its CP group, so every rank holds `T_local = 8` rows of attention state.
- **Replica groups.** `validate_exact_replica_groups` (`glm53_decode_giga_kernel_validation.py`) checks every
  group against these exact layouts:
  - token (query) groups: contiguous blocks of `cp_degree * head_shard` ranks;
  - CP and key groups: contiguous blocks of `cp_degree` ranks;
  - o_proj group: contiguous TP16 blocks;
  - dense/shared TP group: contiguous TP8 blocks.

  The MoE builds its own groups (`moe_exchange.py`): inter-node pairs `[l, l + 64]`, the 64-rank node, and the
  4-rank chip.
- **Fixed model shape.** `validate_frozen_scalar_topology` freezes the shape (the constants are in
  `glm53_decode_giga_kernel_config.py`):
  - 78 layers; layers 0-2 are dense and 3-77 are MoE;
  - one full indexer every 4 layers, offset 3; the other layers reuse their group's selection;
  - 64 query heads, `qk_nope` 192, `qk_rope` 64, `kv_lora_rank` 512;
  - 32 indexer heads of 128, rope 64, top-2048;
  - 256 routed experts, top-8;
  - hidden 6144.

## Layer loop

For each layer of the window (`layer_plan`), `glm53_decode_giga_kernel` runs:

1. **The attention layer** (`attention_block.py`), which returns the attention delta.
2. **The FFN.** On layers 0-2 the kernel adds the delta to the residual (`residual_add`) and runs the dense TP8
   MLP (`dense_block.py`), which returns the residual with its MLP output already added. On layers 3-77 the
   dense two-level MoE (`moe_block.py`) takes the delta (`attn_delta`), folds it into the residual on entry and
   adds its own output at its exit.

The residual stays in SBUF across layers as a 128-partition tile (`residual_stream.py`, `x_tile`). The add
and the norms therefore run on every partition, not on the one or two partitions a row occupies.

Kernel-lifetime state is built once, before the first layer, on both programs and in the same order:
- `AttentionState` (`attention_state.py`): the attention's collective destinations and the resident select's
  constants;
- `HierarchicalMoeExchange`: the MoE's groups and its peer-written buffers;
- `SelectionCarry`: the MLA tables an index-share group reuses.

`reset_trace_names()` runs first, so both programs trace the same tensor names. The backend pairs the
programs' private-HBM collective buffers by name.

## Attention layer

All stages run on both programs, each over its own copies. The in-node collectives are SBUF to SBUF, and
therefore lane-local. The programs exchange data only through `nisa.sendrecv` and the kernel outputs. Program
1 never reads a shared-HBM tensor that only program 0 wrote.

**Front.**
1. RMSNorm of the residual tile.
2. A hidden-row AllGather over the query group.
3. The down projections (`mla_decode_down_proj.py`): `wq_a` and `wkv_a` as one PE pass, without norms.
4. `mla_decode_q_kv_up.py`: the q and kv latent RMSNorms, the `wq_b` up-projection, RoPE and the absorb. Each
   program up-projects half of the rank's query heads. A head AllGather assembles the query group's heads.

At the CP4 pair, the query path spans both CP groups of the chip pair: the hidden-row gather, the latents,
`wq_b`, the absorbs and the indexer query. A rank then holds the same eighth of the query weights as at CP8.
Each rank cuts its own CP group's 8 rows at the runtime offset `query_slot * 8` (`_query_slot`, from
`rank_id`).

**Caches.**
- **MLA latent.** One paged pool per sequence, `kv_cache_all [L, blocks, 1, 32, 640]` uint8, reached through
  `block_table [1, blocks + 1]`. Each 640-byte row holds the E4M3 latent at a static scale (`kv_scale`) and
  the bf16 rope key. A sequence's 32-position blocks are dealt round-robin over its CP group.
- **Indexer keys.** `idx_k_cache_all [L_full, keys, 128]` bf16 is dealt the same way, in the latent's 32-position
  blocks (`idx_rr_block = 32`). Local slot `l` of key rank `r` holds position
  `l + (l // 32) * 32 * (key_size - 1) + 32 r`. The keys a rank scores are therefore exactly the rows its MLA
  core can attend.
- **Writes.** Program 0 writes the step's new rows into both caches.

**Indexer** (`run_attention_indexer` in `attention_indexer.py`, full-indexer layers only).
1. The indexer query is projected (`indexer_q_proj.py`) and gathered over the key group, or over the query group at the CP4 pair, which then cuts its own CP group's rows.
2. Each program scores its own half of the rank's keys whenever each half still holds `index_topk` keys.
   Otherwise both programs score the whole range.
3. A per-step additive residency mask, built once per step (`indexer_residency_masks`), drops future and
   empty slots.
4. The scoring path depends on the window:

| Window | Path |
| --- | --- |
| Trunk, a program's window wider than 32768 keys (the 1M NEFFs: 65536 keys a program at CP8, 131072 at CP4; a CP4 bucket above 256K) | Fused (`indexer_score_topk_fused.py`). The scan runs in 32768-key chunks. Each chunk's top-k runs on GpSimd while the next chunk is scored, and the two programs' tops merge on chip. No score or record goes to HBM. |
| Trunk, a window of at most 32768 keys a program (the smaller buckets) | Stock. `indexer_kv_score` writes the scores, then `indexer_topk_local` selects. When the keys are split, `merge_key_halves_lnc2` merges the two halves. |
| MTP_0 (layer 78) | Stock, then the global merge: the key-group candidate AllGather (`gather_key_candidates_lnc2`), then `indexer_topk_merge`. The draft steps need the global selection. |

Every trunk layer then runs the resident select, whatever its window.

5. On the trunk, the resident select follows (`indexer_resident.py`):
   - The key group exchanges only the ranks' top **values**.
   - Each rank works out the global top-2048 threshold and keeps its own winners.
   - It builds its MLA tables (`prior_index.py`) from them while the exchange runs.
   - Each rank offers `resident_capacity` keys: 512 at CP8, 1024 at CP4, twice its even share. The result is
     exact while no rank holds more than that many of a token's winners.
   - The selected set equals the global merge's except at keys tied at a selection boundary.

**Sparse MLA core** (`mla_decode_attention.py`).
- Each program scores half of the token pairs (`_pair_window`) over the rank's resident tables. Non-indexer
  layers reuse the tables of their index-share group from `SelectionCarry`.
- The core writes its unscaled context and log-sum-exp straight into the exit exchange tile
  (`_pack_context_lnc2`).

**Exit.**
1. The block-sharded `o_proj` runs at TP16 (`_run_block_out_proj`), so the o_proj group is always wider than
   the CP group. One AllToAll over the o_proj group carries each context row together with its lse.
2. Program 0 of each receiver runs the CP combine (`_combine_cp_partials_lnc2`) and hands the combined context
   to program 1; both programs project their half of the output columns.
3. A ReduceScatter returns the rows.
4. The combined context reaches `o_proj` through PE transposes, without passing through HBM.

## Dense layers (0-2)

`dense_block.py` runs the bf16 SwiGLU MLP at TP8. The TP group AllGathers its `8 * T_shard` rows. Each rank
then runs the vendored `core/mlp` TKG path:
- RMSNorm;
- gate/up and down, both column-tiled;
- output in SBUF.

The partial output is ReduceScattered and added to the residual. Each program publishes its own hidden half.

## MoE layers (3-77)

`moe_block.py` implements a dense two-level exchange over whole experts. Each rank holds `256 / 128 = 2` whole
routed experts; expert `e` lives on rank `e // 2`.

1. **Router** (`moe_router.py`). This is the DeepSeek noaux router at `n_group = topk_group = 1`, run on program
   0 over the residual tile: sigmoid scores, the selection bias, top-8, renormalization and
   `routed_scaling_factor`. Its dense affinities ride in the rows.
2. **Dispatch.** An inter-node AllGather, then an AllGather over the node. Every rank then holds every row of
   the round.
3. **Experts** (`moe_expert.py`, `expert_lnc2`).
   - `expert_lnc2` runs all of a rank's experts on one tile of up to 128 rows and sums them: the two routed
     experts weighted by their affinities, or the shared expert's two TP8 sub-experts unweighted. A row not
     routed to an expert has affinity 0.
   - The weights are the checkpoint's block-FP8 E4M3 payload with 128x128 block scales. A block scale changes
     every 128 contraction rows, so it can't be applied to a PSUM sum. Each streamed weight tile is
     dequantized on chip instead, payload x scale rounded to bf16, rotating over the Scalar and Vector engines.
     The matmuls run in bf16.
   - The two programs split the gate/up contraction over their hidden halves, exchange the partials and sum
     them. Down then produces each program's own hidden half.
   - The block-scale tables and the first gate/up chunks are prefetched while the dispatch collectives are in
     flight: 3 chunks on the dense pass, 4 on the compacted pass.
4. **Compacted pass** (CP4 pair, 256 rows).
   - The rows routed to either local expert are compacted first. Program 0 loads all 256 rows' affinities in
     one static DMA, and both programs pick the rank's columns with an on-chip mask built from `rank_id`.
   - The first 128-row tile (`_compacted_tile_lnc2`) always runs. A second tile runs in a zero-or-one-trip
     `fori_loop` only when more than 128 rows are routed. Its trip count is held in `HierarchicalMoeExchange.trip_register`.
   - Weights in the loop body load through the Sync queue's hardware DGE (`LOOP_WEIGHT_DMA`).
   - CP8's 128 rows, and the MTP draft steps' single row per rank, take the dense one-tile pass
     (`_dense_tile_lnc2`).
5. **Shared expert.** It runs at TP4 on the chip, as two TP8 shards per rank, each with its own scales. Its own
   chip AllGather and ReduceScatter overlap the routed stage.
6. **Combine.** A node ReduceScatter, then an inter-node ReduceScatter, in the reverse of the dispatch order.
   The residual add is folded into the exit.

**Collective destinations.** The dense pass's collective destinations rotate over two kernel-lifetime buffers
per call site (`HierarchicalMoeExchange.cc_dst`). Because no other tensor shares those addresses, the
compiler marks the attention's context AllToAll as safe to run without its handshake; the runtime skips it
when `NEURON_RT_DBG_RDH_DOUBLE_BUF=1` is set (see the README).

## MTP round (`enable_mtp=True`)

`mtp_block.py` implements the round. It follows GLM-5.2/5.3's IndexShare + KVShare draft chain:

    MTP_0 (layer 78 over the newly committed rows) -> MTP_1..6 -> embed [committed token, 7 drafts]
      -> 78-layer verify -> model.norm + lm_head + argmax -> greedy accept

- **MTP_0.** It embeds the committed rows and applies `enorm`/`hnorm` plus `eh_proj` (column-sharded, then
  AllGathered). It runs layer 78's attention, with the indexer and cache writes, and layer 78's MoE.
- **MTP_1 to MTP_6.**
  - Each step runs one live row per sequence, reuses MTP_0's selection, writes no cache, and attends only to
    cache rows up to `N - 1`.
  - Each step carries the previous step's hidden state after `shared_head.norm`.
  - The draft head is the target `lm_head`, vocab-sharded over one 64-rank group per node.
- **Verify** (`mtp_verify_entry`). It embeds the committed token plus the drafts over the query group. With
  `mtp_forced_drafts` and the flag `mtp_force_drafts = 1`, the round instead verifies the given tokens in
  slots 1-7. A server uses this to prefill 8 prompt tokens per round on the same NEFF.
- **Head and accept** (`mtp_verify_head`). Final norm, `lm_head`, argmax and greedy accept. The round returns:
  - `tokens`: the target token of every row;
  - `accepted`: the drafts kept per sequence;
  - `drafts`;
  - `next_hidden`, which feeds the next round's `mtp_*` inputs.
- **Gating outputs.** With `emit_mtp_logits`, the round also returns the verify and draft logits and the draft
  hiddens.

## Outputs and the latent-cache stacks

The outputs are `MTP_OUTPUT_NAMES`, or `DEFAULT_OUTPUT_NAMES` for the plain step.
- **Aliasing.** The caches are aliased in place.
- **Stack limit.** One latent-cache tensor stays under 4 GiB, because a layer's view is addressed by a DMA
  byte offset.
- **Split.** `kv_cache_stack_starts` splits the layers over 1 + `kv_cache_hi*_all` stacks:
  - two stacks at CP8 1M;
  - four at CP4 1M.
- **Order.** The upper stacks are appended to the outputs after the round's outputs. The host output map
  depends on this order.

## Sequence buckets

`indexer_key_limit` is a trace-time argument. At N > 0, every indexer layer scores only the keys that hold
positions below N:
- With round-robin keys, that is the first `max(ceil(N / key_size), index_topk)` local keys, rounded up to 128.
- The bucket is exact for any batch whose positions all stay below N.
- CP8 serves buckets at 8192, 20480, 40960 and 98304 as well as the full 1M; the compile targets also build
  262144 and 524288.
- A server runs each round on the smallest NEFF that covers every sequence.

A bucket whose program window is at most 32768 keys takes the stock score and local top-k; a wider window takes
the fused indexer, which asserts whole 32768-key chunks.

## Constraints that are easy to break

- **Allocation symmetry.** Shared-HBM allocations must be symmetric across the two programs. The residency
  mask is built by both programs for this reason, and both write the same values.
- **Collective destinations.** The token-group gathers write into `kernel_sbuf_tile`. Those tiles live for the
  whole kernel, so the compiler can drop the pre-handshake. Per-layer candidate and resident gathers must stay
  per-layer: kernel-lifetime destinations there drifted run to run.
- **Name pairing.** Tensors are paired across programs by `unique_name` order. Allocations made on one
  program only shift every later name.
- **Descriptors.** Streamed weights and other static DMAs run on precomputed descriptors
  (`dge_mode.none`). A runtime-offset DMA, a gather or a load inside a runtime loop needs DGE.
- **Program 0 writes.** The cache scatters are whole-step and idempotent, so exactly one program (program 0)
  owns them.
- **E4M3 range.** Trn2's E4M3 maximum is 240. The weight convention for larger blocks is in the README.
