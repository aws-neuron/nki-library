# GPT-OSS EAGLE3 draft GIGA kernel — self-contained package

The decode kernel of the EAGLE3 draft head for GPT-OSS-120B on Trn3 at LNC 1. The draft head
is one Llama decoder layer with a dense SwiGLU MLP, so this package carries no MoE, router,
expert parallelism, sliding window or MXFP4. Like `../c128spec_giga_kernel/`, it is a vendored
copy of its dependency closure re-rooted under `draft_giga_kernel/`: every import resolves
inside this package, so it neither depends on nor collides with the surrounding `nkilib` tree.

The copy is deliberate. The target GIGA kernels retune their shared core files (DMA queues,
instruction order) release by release; importing those files would change the draft program
with every target tune. With its own copy, the draft program changes only when this package
changes.

## Entry point

```python
from nkilib_src.nkilib.models.gpt_oss.draft_giga_kernel.experimental.gpt_oss.draft_decode_layer import (
    eagle3_draft_decode_kernel,
)
```

`eagle3_draft_decode_kernel` runs the whole draft step of one decode step in one call. It
folds the `fc` projection of the target's three aux hidden states (column-parallel over TP,
with its masked RMSNorm), runs pass 0 of the draft layer on every token of the step, then
`n_rec` recurrent passes of one token per sequence. Between passes it maps the sampled ids
through `d2t_table` and builds the next embedding ids on chip. It returns the `[B, 1 + n_rec]`
draft ids in the target vocabulary, the `[B, 2 + n_rec]` stacked ids (bonus token first)
when `bonus_ids` is given, and the K and V caches it updated in place.

Each pass runs the vocabulary-sharded token embedding gather, the two EAGLE3 input norms (two
independent padding-aware RMSNorms over the halves of `concat(embeds, target_hidden)`),
attention (QKV, RoPE, paged attention with the in-kernel KV write and an optional packed fp8
KV cache, output projection), an all-reduce over TP, residual add #1 from the normed
target-hidden half, the post-attention RMSNorm and dense SwiGLU MLP, a second all-reduce and
residual add #2, and the sampling tail: final norm, lm_head over the lm_head group, and a
cross-rank argmax that exchanges one value and one index per row. With lm_head data
parallelism the tail first gathers the sampled rows of the lm_head DP column.

## Caller contract

- Tokens are replicated across TP (not sharded) and heads are sharded, so both collectives
  are all-reduces.
- Collective groups are passed as tuples of tuples of global ranks; the kernel builds the
  `ReplicaGroup`s itself and reads the group sizes from them. The lm_head group is the TP
  group times the lm_head DP column.
- The tensor shapes carry the step layout: `B_attn` and `S_tkg` come from
  `kv_cache_update_idx0`, `n_rec` from `kv_cache_update_idx_r`, and the number of aux
  hidden states from `aux0`. The kernel checks the other per-step tensors against them at
  trace time.
- The head must be an EAGLE3 head with `norm_before_fc` and `norm_before_residual`: the
  kernel always norms the aux hidden states before `fc`, and the residual of add #1 is the
  normed target-hidden half. A head without either needs a different kernel.
- `eps` is the model's RMSNorm epsilon. With a padded hidden width (`H` > `hidden_actual`,
  3072 > 2880 for GPT-OSS) the caller passes the real width as `hidden_actual`:
  - the input norms and the `fc` norm divide by the real width and take `eps`;
  - the MLP's fused norm and the tail's final norm divide by the padded width, and the
    kernel gives them `eps * hidden_actual / H`. The caller pre-scales
    `post_attn_layernorm_weight` by `sqrt(hidden_actual / H)`, which makes the MLP norm the
    model's padding-aware norm. `final_norm_weight` is the checkpoint's gamma: the padded
    width scales every logit by the same positive factor, which no argmax sees;
  - the padding columns of the residual stream stay at zero: the embedding rows, the output
    and down projections and the `fc` output columns are zero-padded, as the checkpoint is.
- `fc_norm_mask` is a uint8 `[1, n_aux * H]` mask, 1 on a real column of the aux layout,
  `hidden_actual` real columns per `H`, and the `fc_weight` rows at padding columns are
  zero. The padding columns of `aux0` may hold anything, inf and NaN included: the fc norm
  drops them with a select.
- An fp8 KV cache holds `K * k_scale` and `V * v_scale`. The caller folds the inverse scales
  into the attention: `softmax_scale = 1 / sqrt(head_dim) / k_scale`, and `W_out` divided by
  `v_scale`.
- `dp_row_offset` is the lm_head DP rank times `B_attn`.
- The kernel returns the draft ids, the stacked ids when `bonus_ids` is given, then
  `K_cache` and `V_cache`. It writes the caches in place, so the caller aliases them input
  to output.
- `B_attn * S_tkg <= 128` and `S_tkg <= 96`; above either bound the QKV dispatch would need
  the prefill kernel, which this decode-only package does not contain. The sampled rows of
  the lm_head DP column, `B_attn * lm_head DP`, are at most 128 as well.

The package reads no environment flags that change the program; only the library's logger
reads its `NKILIB_LOG_LEVEL` settings. Where a shared core file reads a flag, the copy here
keeps the path the flag's default selects, fixed in the code.

## Test

`test/integration/nkilib/experimental/gpt_oss/test_eagle3_draft_decode_golden.py` compares the
kernel with its fp32 torch reference in `experimental/gpt_oss/draft_decode_layer_torch.py` on
every rank, on trn3 only. The reference chains one layer per pass, with the caches carried
from pass to pass. Cases:

- `fp8_dp2`: TP 8 x lm_head DP 2 (16 ranks), B_attn 8, S_tkg 4, n_rec 2, packed fp8 KV with
  scales, the 64000-entry draft vocabulary with d2t, bonus ids, and inf and NaN in the
  padding columns of the aux hidden states. The layer shapes are GPT-OSS-120B's, but the
  tail scores 16 rows per pass; at lm_head DP 16 it scores 128, which no case covers.
- `full_vocab`: TP 8, B_attn 16, S_tkg 4, n_rec 2, bf16 KV, no bonus ids, and the
  201088-entry vocabulary with an identity d2t, so the 25136-column shard needs the chunked
  argmax.
- `B1_S9`: TP 8, B_attn 1, S_tkg 9, n_rec 1, bf16 KV: a token count that is not a multiple
  of TP, on the non-swapped QK attention path, with `eps` 1.0 so that the norms depend on
  it.

Each sequence owns its cache blocks and writes the slots of its own positions after a random
prior context. The slots the step writes start out holding a large constant, so a pass that
read a slot before the earlier pass wrote it would fail. The gate is the draft and stacked
ids, equal to the reference or a reference near-tie (2^-6 relative), and, after a check that
every cache element is finite, per-token cosine >= 0.99 and relative L2 <= 0.10 on the
caches. A sequence that takes a near-tie id is not checked after that pass, and the cache rows
a sequence writes after a pass with a reference near-tie are not checked either.

```bash
pytest -c test/pytest.ini test/integration/nkilib/experimental/gpt_oss/test_eagle3_draft_decode_golden.py \
    --platform-target trn3
```

## Status

Experimental. Written for GPT-OSS-120B EAGLE3 speculative decoding on Trn3, one call per
decode step, next to the c128spec target GIGA kernel.

## Differences from `c128spec_giga_kernel`

Most of the Python files are byte-identical copies of `../c128spec_giga_kernel/`, which keeps
a diff against it down to the draft's own changes. The others:

- the shared core files that read environment flags (attention, QKV, output projection, the
  RMSNorm, the attention block): each keeps the path the flag's default selects, without the
  flag, and without the tuning parameters that only the target kernels set. So the QKV and
  RMSNorm copies keep the fused QKV norm in its default form, which defers the 1/RMS past the
  matmul (FlashNorm). The draft does not use that norm: it runs its own input norms and calls
  attention with `rmsnorm_X_enabled=False`.
- `core/qkv/qkv.py`: without the prefill QKV kernel; a configuration that would need it
  fails a `kernel_assert`.
- `core/utils/dma_names.py`: the naming scope only, without the instruction-handle table;
  `core/utils/kernel_helpers.py`: without the environment-flag helpers, which nothing here
  calls.
- `experimental/trace_caches.py` and `experimental/transformer/__init__.py`: no MoE state or
  MoE reference.
- the package `__init__.py` files, which document and export the draft kernel.
- new: the dense MLP path and its references (`core/mlp/`, `core/rmsnorm/`), copied from
  `nkilib/core/`, and the draft kernel and its torch reference in `experimental/gpt_oss/`.
