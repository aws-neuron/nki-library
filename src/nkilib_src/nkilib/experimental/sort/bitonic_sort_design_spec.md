# Bitonic sort: design note (phases 1 and 2, key + payload network)

## Scope

`bitonic_sort(x, descending, stable, values_only, lengths)` sorts every row of a 2-D tensor `[R, N]` of
fp32, bf16, fp16 or int32 and returns what `torch.sort(dim=-1)` returns: values and int32 indices
(`bitonic_sort_torch_op` widens them to int64). Any R works, up to 2^32 padded elements for rows over
partitions, which gather by uint32 offsets. The kernel runs as one program (LNC=1) or two (LNC=2, see
LNC=2). A row sits on one SBUF partition (phase 1) or spans 2 to 128 partitions (phase 2),
up to N = 2^19. Float rows over partitions that return indices, up to 2^18 elements, can instead take one pass
of a key + payload network (NeuronCore-v3 and later). Longer float rows, up to 2^23 elements, sort as blocks
of 2^18 in SBUF merged through HBM (see Long rows). `sort_supported(shape, dtype, descending, stable,
platform, values_only)` runs the kernel's own check on the host.

- `values_only=True` returns only the values. Float rows then take one network over the values.
- `lengths` (`[R]` int32, optional, clamped to `[0, N]`) sorts only `x[r, :lengths[r]]`. The positions
  after it keep their values and their own indices.
- `bitonic_argsort(data, descending, output_in_sbuf)` is the argsort subkernel for up to 128 rows, with
  data and indices in HBM or SBUF, the interface of `argsort_unstable` without its N % 8 rule. Indices in
  SBUF take 4N bytes per partition, plus the row itself when the data is in SBUF, and 1-D data gets them
  as `[1, N]`.

Semantics match torch.sort: NaN is larger than every number (last ascending, first descending),
-0.0 equals +0.0, and `values == x[indices]` bit for bit, including NaN payloads. The result is always
stable, in both directions, so `stable=False` returns the stable order (a valid unstable result).
Values-only rows return NaN as the default quiet NaN, and zeros may change sign among themselves.

## Algorithm

Each row is padded to `L = 2^S` and sorted by a sortable key (32 bits, 16 for bf16 and fp16) in
least-significant-digit passes. Each pass runs a full bitonic network over packed words:

| | word (read as fp32 by the network) |
|---|---|
| pass 1 | `digit_1(key) << S \| original_position` |
| pass t | `digit_t(key) << S \| position_after_pass_t-1` |

- **Keys.** fp32: `x + 0.0` turns -0 into +0, positives get the sign bit set and negatives are
  inverted, so unsigned order is value order; every NaN becomes `0xFFFFFFFF`. bf16 and fp16 use the
  same rule on 16 bits, with both zeros mapped to the +0 key. int32 flips the sign bit. Descending
  inverts the key, so NaN becomes 0 and sorts first. Pads and positions past a row's length get the
  all-ones key and have the largest positions, so they sort last and never move.
- **Exact min/max.** The Vector Engine's fp32 min/max return one operand bit for bit (checked on
  trn2, denormals included). Words below `2^30` are non-negative finite fp32 values whose order is
  the integer order. 31-bit words also use the negative patterns: `w < 2^30` maps to
  `w ^ 0xBFFFFFFF` (sign set, low 30 bits inverted) and `w >= 2^30` to `w - 2^30 + 1` (a GpSimd
  integer add), so +0.0 never appears and the -0.0 word stays below the smallest positive one. The
  position makes every word unique, so each pass is a stable sort, and LSD order makes the whole sort
  stable by the full key.
- **Digits.** `choose_digits` takes the fewest passes that 31-bit words allow, with digits as even as
  possible: one pass for 16-bit keys up to `S = 15`, two 16-bit digits for 32-bit keys up to `S = 15`
  (31-bit words at `S = 15`, which saves a third pass for `[1, 32768]`), three passes of 11, 11 and
  10 bits from `S = 16` to 19.
- **In-partition network.** Mirror form: the first substage of stage `k` pairs element `t` of each
  `k`-block with `k-1-t`, the rest pair `i` with `i+j` for `j = k/4 ... 1`. Every block ends
  ascending, so there are no direction masks. A substage is two `tensor_tensor` instructions, min into
  the low view and max into the high view, between ping-pong buffers. Access patterns come from the
  planner and have at most 3 free dims, the first being the rows of a batch.

`_bitonic_plan.py` holds the layouts, schedules, digits, batching and SBUF budget, and picks the
layout with the lowest estimated time (`_estimate_us`, fitted to trn2 measurements). Both the kernel
and the host NumPy model replay that one description. The choice between key digits and the key + payload
network is described with that network below.

## Layout 1: one row per partition

Up to 128 rows per tile, a row of `L <= 8192` words (fp32, SBUF-bound) on one partition. Between the
passes, each pass-1 position fetches its element's high digit. At the end, the final index is
composed (`pass_1_index[pass_1_position]`) and the values are gathered from a compute-written copy of
the input. All gathers are `nc_n_gather` calls of at most 512 indices; for rows longer than 512, the
digit and index tables pack two 16-bit entries per word. A 16-bit key takes one pass and only the
value gather. Rows shorter than 4096 are batched, up to `4096 / L` rows per partition, so each
instruction covers at least 2048 pairs.

## Layout 2: rows over partitions

Element `q` of a row sits on partition `q // F` at free position `q % F`, `F = L / P_r` (a multiple
of 128), and a tile holds `128 / P_r` rows on consecutive partition groups. Few long rows spread over
all partitions; `[1, 8192]` takes 244 us this way against 2.80 ms on one partition.

- **Network.** The first `log2(F)` stages sort each partition's `F` words in mirror form. The later
  stages merge across partitions in the standard bitonic form: stage `K` compares partitions at
  distances `K/2 ... 1` (local index XOR distance), then runs the half-cleaners `F/2 ... 1` within each
  partition. The direction of a comparison is a property of the partition, so it is applied as a
  sign: a partition that must end descending, or that keeps the larger word of a cross-partition pair,
  holds its words negated (an XOR of the sign bit by a per-partition mask). Every partition then keeps
  `min(own, -partner)` in one `scalar_tensor_tensor`. The schedule ends with every partition positive.
- **Partner moves.** Two-input instructions read both inputs from the same start partition, so each
  cross step first copies the partner words into a buffer: `nc_stream_shuffle` within a 32-partition
  quadrant for distances below 32, and `tensor_copy` of whole partition blocks (start partitions 0, 32,
  64, 96; Vector and Scalar engines alternating) for distances 32 and 64. The shuffle moves fp32 views
  of the words: nki's simulator passes shuffle data through float32, which would round uint32 words
  above 2^24, and the hardware moves the bits either way.
- **Gathers.** Each element carries a payload (value bits, original index). Before a pass, the
  payloads are written to an HBM table at row offset + position. After it, every element fetches the
  payload of its source by indirect DMA, then rebuilds its key from the fetched value bits. A batched
  indirect DMA reads its `[128, 64]` index block column-major and writes rows in order, so each
  `128 x 128` block of indices is transposed on the Tensor Engine (fp32 view, bit-accurate on trn2)
  and reordered by four `64 x 64` copies. A gather costs about 2.9 ns per element; 8-byte rows cost
  the same as 4-byte rows.

## Key + payload network (rows over partitions, one pass)

An exact bitonic sort of fp32 (key, payload) pairs, adapted to the rows over partitions of this kernel
(`_bitonic_kv.py`). Every element
carries an fp32 key and an fp32 integer payload through one network, so the digit passes and the gathers
between them go away. It sorts fp32, bf16 and fp16 rows with indices (`bitonic_sort` without `values_only`,
and `bitonic_argsort`); int32 keys keep the digit passes, since an fp32 compare is exact for them only below
2^24 and the kernel cannot see the range.

- **Layout.** As layout 2: element `q` on partition `q // F`, `F = L / P_r` a power of two in [128, 2048],
  `128 / P_r` rows per tile, tiles batched up to 4096 words per partition. Rows of up to 2^18 elements.
- **Exchange.** A pair swaps when `key_a > key_b`, or when the keys are equal and `payload_a > payload_b`.
  Keys move by min/max, bit for bit; -0.0 and +0.0 compare equal, so their order follows the payload.
  Payloads move by an add and a subtract of the swap delta: with `d = payload_b - payload_a` and the swap
  flag `s`, they become `payload_a + s * d` and `payload_b - s * d`, exact because every payload is an
  integer below 2^22. Ten Vector Engine instructions over half the words of each partition.
- **Network.** The first `log2(F)` stages sort each partition in mirror form, as layout 2. Stage `K` of the
  merges across partitions runs its partition distances `K/2 ... 1` on 128 x 128 Tensor Engine transposes
  (partition `p` of a block becomes free position `p`, so a partition distance becomes a free-axis distance;
  bit exact for fp32 on NeuronCore-v3 and later, not for inf on v2), then its half-cleaners within each
  partition. A block that must end descending holds its keys and payloads negated (an XOR of the sign bit by
  a per-partition mask), so every exchange is ascending: `log2(P_r) + 1` sign flips per network. The
  transposes ping-pong in the two network buffers; keys are copied back from PSUM by the Vector Engine and
  payloads by the Scalar Engine.
- **Encoding.** The key is `x + 0.0` ascending (both zeros become +0.0) and `0.0 - x` descending; min / max
  with an infinity from the constant tile turn NaN into +inf ascending and -inf descending; positions past a
  row's length (or N) get +inf. The payload is `2 * position + sign bit + 2^21 * flag`, the flag set for NaN
  ascending, for every number descending and for every past position. So NaN follows +inf ascending and
  precedes it descending, past positions sort last in position order, and equal keys keep their positions:
  the result is torch.sort(stable=True)'s.
- **Decoding.** The index is `payload >> 1`. The values come from the sorted keys, negated back descending,
  with the payload's sign bit OR-ed in: every zero key is +0.0, so this restores -0.0 and changes nothing
  else, and 16-bit values convert back exactly. Positions past a length take back the input. NaN payloads
  are not in the keys: a batch that holds a NaN gathers its values from an L-aligned copy of the input by
  indirect DMA instead, in an `nl.fori_loop` whose bound is a register holding min(NaN count, 1). The values
  are then `x[indices]` bit for bit, as with key digits.
- **Choice.** For every shape the planner takes the best key-digit layout by `_estimate_us` and the best
  key + payload partition count, and compares the two on models fitted to neuron-bench device times of
  `bitonic_sort` on trn2 (60 key + payload configs, relative error rms 1.2%, max 7%; 44 key-digit configs,
  rms 2.3%, max 7%). The key + payload network is taken when its estimate is lower by more than 3%. On the
  measured shapes this picks the faster method everywhere except two that keep key digits: [64, 2048] fp32
  (key + payload 3.4% faster) and [8, 8192] bf16 (0.7%). Key + payload takes every measured fp32 shape of up
  to 32 rows from 384 elements on; key digits keep 64 rows and more of up to 2048 elements, the benchmarks'
  [128, 4096], [128, 8192], [256, 4096] and [4096, 256], single rows of 256 and 16-bit rows of up to 32768
  elements (one digit pass).
- **SBUF.** Two key and two payload buffers, three half-width exchange buffers, the input rows, and the
  payload base with the positions it is built from: 8.5 words per element of a batch plus under 1 KB, 70 KB
  per partition at F = 2048.

## Long rows (blocks merged through HBM)

Float rows (fp32, bf16, fp16) longer than 2^19, without lengths, on NeuronCore-v3 and later
(`_bitonic_long.py`, taken when `check_shape` rejects the row and `long_reason` accepts it).

- **Encoding.** Every element carries an fp32 key and an fp32 integer payload, `2^23 * flag + position`, and
  the row sorts by (key, payload) ascending. The key and flag are those of the key + payload network: `x + 0.0`
  with NaN as +inf ascending (flag on NaN), `0.0 - x` with NaN as -inf descending (flag on every number).
  Positions past N hold NaN ascending and -inf descending, which encode as key +inf with the flag set, so
  they sort last. Payloads stay below 2^24, so their differences are exact: a padded row holds at most 2^23
  elements.
- **Blocks.** The row is padded to `k` blocks of `C = 128 * 2048 = 2^18` (`k` a power of two, at least 2),
  each on 128 partitions of 2048 words. Each block is sorted in SBUF by the network of `build_kv_schedule`;
  an odd block holds its keys and payloads negated, so it sorts descending in its true order.
- **Merges.** `log2(k)` bitonic merge levels. The merge of runs of `S` elements compares blocks at distances
  `S / 2C ... 1`: two blocks are streamed from HBM into one `[128, 2C/128]` buffer and exchanged element by
  element with the network's compare-exchange. The first exchange of a level moves both halves to the
  output's sign (the first half's run is held positive, the second negated). The exchange at distance 1
  leaves both of its blocks bitonic, so it merges them in SBUF before they go back to HBM, with only the last
  stage of the network (the cross-partition half-cleaners on transposed words, then the in-partition ones). A
  run that must end descending is held negated, so every exchange is ascending; the last level is ascending.
- **Outputs.** The index is the payload's position field. Values are gathered by index (indirect DMA) from a
  padded copy of x, written while the blocks load, so they are `x[indices]` bit for bit, also with
  `values_only`. Its row stride is the padded length, a power of two, so the gather offset `row * padded |
  position` is exact in uint32 and pad positions stay inside the copy.
- **Limits.** At most 2^27 padded elements over all rows (1 GiB of key and payload scratch, plus a gather
  table of the input dtype with values, 0.5 GiB for fp32), since every row and block is unrolled. No lengths;
  `bitonic_argsort` returns long rows' indices in HBM only.
- **Schedule.** `long_schedule(k)` lists the block sorts and exchanges of one row; the unit tests replay it in
  numpy (block sorts as full sorts, merges as the half-cleaner cascade) for k = 2 to 32.
- **Measured** (one program traced at LNC=1 inside an LNC=2 graph, device latency on trn2 / trn3, inputs with
  heavy ties, NaN, +-inf and +-0, values and indices bitwise equal to the reference): argsort fp32 `[1, 2^18]`
  (one network) 2.06 / 1.62 ms, `[1, 2^19]` 6.06 / 5.38 ms; long rows `[1, 600000]` 10.06 / 7.81 ms (padded
  to 4 blocks), `[1, 2^20]` 10.08 / 9.24 ms, `[1, 2^21]` 22.31 / 17.35 ms, `[4, 2^20]` 40.44 / 37.07 ms; sort
  bf16 `[1, 2^20]` with values 12.23 / 11.05 ms. Compile time grows with rows times blocks, since every row
  and block is unrolled: 46-52 s for one row of 2^20, 233 s for 2^21, 354 s for 2^23, 643 s for 17 rows of
  2^20 (trn2).

## LNC=2

Each program reads its id with `program_id(0)` while it is traced, so each traces its own share of the call
(`_bitonic_lnc.py`):

- **Several rows** (R >= 2): program c sorts a contiguous range of rows with its own plan; the two ranges differ
  by at most one row (`get_lnc_shard`; program 0 takes the odd one, so R = 129 splits 65 / 64). A shard never
  needs more tiles than a split into whole 128-row tiles would, and its plan can spread fewer rows over more
  partitions. A shard is a dim-0 slice of each HBM tensor. Rows past one network split the same way.
- **Same control flow.** At LNC=2 both programs must run every dynamic loop the same number of times
  (NCC_IXGM002 when their basic blocks differ; a loop that runs more often on one program aborts at run time).
  The key + payload path's NaN fallback gather runs once for each batch that returns values and holds a NaN, so
  its trip count depends on each program's own rows; at LNC=2 those batches gather their values by index
  unconditionally. A dynamic loop whose trip count both programs read from the same input would be fine.
- **One float row** with indices of 2^15 to 2^19 elements, or of any kind past 2^19: the row is sorted as blocks
  over both programs, on the long-row machinery. Rows up to 2^19 are cut into 2 blocks (4 once they pad to 2^19)
  of `128 x F`, F from 128 to 1024; longer rows keep their 2^18-element blocks. `long_schedule` is cut into
  phases whose steps touch disjoint blocks (the block sorts, then each merge level and distance); each phase's
  steps and the final block stores alternate between the programs. After each phase a `core_barrier` waits on
  the shared scratch that later steps read: the payloads always, the keys before every phase but the last, and
  the gather table, which only the block sorts write, after them. That scratch is in shared HBM and 2-D (the
  barrier takes access patterns of 2 to 5 dimensions).
- **Any other single row** (int32 keys, values only, lengths, or shorter than 2^15) is sorted by program 0;
  program 1 has nothing to do. Values-only rows stay there because the block path is slower for them than their
  single values network ([1, 2^16] fp32: 0.17 ms on one program, 0.42 ms as two blocks).
- **`bitonic_argsort`** at LNC=2 takes its data and indices in HBM only, and then any number of rows (as it does
  at LNC=1 with both in HBM; 128 rows with either in SBUF).
- **LNC=1 is unchanged**: with one program every call keeps its single-program code path and NEFF.

## Values only

Float rows need no key digits, indices or gathers: one network runs over the fp32 values (bf16 and
fp16 convert exactly). min/max ignore a NaN operand, so NaNs become +inf (descending: the values are
negated and NaN becomes -inf), are counted per row (a block-diagonal matmul sums the partitions of a
row in layout 2), and are written back at the end: the last positions ascending, the first
descending. The compiler takes no inf or NaN immediates, so they come from a bit-pattern constant
tile. int32 values sort by key digits, as with indices, and skip the index store.

## Per-row lengths

Lengths are loaded per batch and clamped to `[0, N]`. Positions at or past a row's length get the
all-ones key, so every pass leaves them in place with their own indices. Values-only rows give them
the infinity that sorts last before NaNs are counted, and restore them from the input at the end. In
layout 2 a DMA cannot spread one length over a row's partitions, so every partition reads all of the
batch's lengths (a stride-0 read) and keeps its own row's with a one-hot product. The key + payload
network reads them the same way and gives past positions the +inf key and the order flag. The SBUF estimate
always counts the length buffers.

## SBUF budget

Layout 1 uses four `L`-word buffers per batch (two network buffers, key/digits, index), the `N`-word
gather source and a shared `L`-word iota: `4 * (5L + N)` bytes per partition, so `L = N = 8192` needs
196,608 B against trn2's 212,984 B (`nl.tile_size.sbuf_fmax_bytes`). Layout 2 uses eight `F`-word
buffers for 32-bit keys (two network buffers, partner, key, index, position, two for the payload)
plus under 2 KB: `F = 4096` (`N = 2^19`) needs 131,688 B.

## Results (trn2, one NeuronCore, device latency)

| shape | dtype, mode | key digits | key + payload | CPU round trip |
|---|---|---:|---:|---:|
| [1, 32768] | fp32 | 460 us | 285 us | 2.92 ms |
| [1, 32768] | fp32, values only | 106 us | | |
| [8, 65536] | fp32 | 7.99 ms | 3.15 ms | 62.2 ms |
| [8, 65536] | fp32, values only | 746 us | | |
| [1, 131072] | fp32 descending | 2.30 ms | 1.01 ms | 12.8 ms |
| [1, 131072] | fp32 descending, values only | 291 us | | |
| [1, 262144] | bf16 descending | 3.05 ms | 2.07 ms | 22.5 ms |
| [1, 262144] | bf16 descending, values only | 558 us | | |
| [1, 16384] | int32 in [0, 64) | 263 us | | 1.04 ms |
| [1, 8192] | fp32 (phase 1: 2.80 ms) | 244 us | 158 us | 0.73 ms |
| [8, 4096] | fp32 (phase 1: 1.08 ms) | 366 us | 192 us | 2.45 ms |
| [128, 4096] | fp32 | 1.09 ms | | |
| [128, 4096] | fp32, values only | 401 us | | |
| [128, 4096] | bf16 | 559 us | | 5.51 ms |
| [128, 4096] | int32 | 1.07 ms | | 4.61 ms |

Rows with indices are stable; fp32 rows are random normal. Phase-1 shapes on one partition keep
their phase-1 latency. The key + payload column is the method the planner picks for those shapes; the key
digit column is the kernel before it (and the method for the others).

- **Stock PyTorch.** On trn2, neuronx-cc rejects `torch.sort` on the device (`NCC_EVRF029`). For the
  phase-2 shapes, `torch.topk(k=N, sorted=True)` hits the same error or exceeds the instruction limit
  (`NCC_EVRF007`, 50 M instructions for `[1, 131072]`). The default path is then a CPU round trip
  (device to host, `torch.sort`, back), which the kernel beats by 3.0x (`[1, 8192]`) to 83x
  (`[8, 65536]` values only).
- **Selection sort.** Against the max8-based `argsort_unstable` subkernel (indices only, one row),
  selection is faster up to N = 256 (47 us vs 61 us). Bitonic wins from N = 512 (86 us with the key +
  payload network, 100 us with key digits, vs 116 us); at N = 2048 it takes 120 us over 16 partitions
  (211 us with key digits) against 1.25 ms.
- **Where the time goes.** A two-input Vector Engine instruction costs about 0.15 us plus 1.04 ns per
  element of a partition, and consecutive instructions add about 0.2 us of issue gap. Rows over
  partitions have few elements per partition, so their networks are bound by instruction count:
  `[1, 32768]` (F = 256) runs two passes of 282 network instructions, about 0.5 us each (92
  substages of two, 28 cross steps, 35 partner moves, 35 sign flips), and its two gathers take about
  95 us each.
- **Targets.** `[1, 32768]` with stable indices takes 285 us with the key + payload network (460 us with
  key digits): under 353 us; the values-only sort takes 106 us. `[128, 4096]` in 0.6 ms is reached only with
  values only (0.40 ms); with exact keys, stable indices and bitwise values the phase-1 network floor is
  0.71 ms.
- **Key + payload network.** Single rows of 2^14 to 2^18 elements take 180, 285, 510, 1006 and 2069 us
  with values and indices (172 to 2055 us for `bitonic_argsort`). The network is bound by Vector Engine
  instructions: about 0.08 us each plus 0.97 ns per element of a partition, so rows over fewer partitions
  (larger F) cost more: [1, 16384] takes 180 us over 128 partitions and 689 us over 16.

## Rejected alternatives

- **Predicated compare-exchange** (one predicate per pair, key, index and payload moved by predicated
  copies): 5 two-input instructions per pair and substage unstable, 8 stable, against 4 for two
  min/max passes. `tensor_copy_predicated` is 2x slower on runs of 1 or 2 elements and rejects 64-bit
  elements; GpSimd has no fp32 compare and its int32 compare costs 8.4 ns per element.
- **Mirror form across partitions** needs a partition reversal per stage. Tensor Engine transposes per
  stage cost about the same as the partner moves and complicate the schedule. Computing both min and
  max and then selecting takes more instructions than the sign rule.
- **Gathers:** `[128, 1]` index blocks are 3x slower than `[128, 64]`; `[128, 128]` blocks hang the DMA
  queue on trn2. Sorting by destination to turn the gathers into permutations costs about two more
  passes. In-partition gathers from replicated tables run out of SBUF for long rows.
- **Words:** XOR-mapping 31-bit words onto signed patterns makes -0.0 and +0.0 tie; 30-bit words only
  take three passes at `S = 15`.
- **Key + payload network, other choices.** Gathering the values by index every time (instead of from the
  keys) costs 2.9 ns per element, 760 us at 2^18. Padding every row to 2^14 over all 128 partitions (the
  adapted kernel's layout) costs 182 us for a row of 2048 that takes 120 us over 16 partitions. Negating
  every descending block before each stage and back after it (the adapted kernel) takes two instructions
  per level and per buffer, with per-element signs for the in-partition levels; the mirror form needs none
  there. A separate pair of transposed buffers is not needed: the transposes ping-pong in the network's.

## Next steps

- int32 keys on the key + payload network: a key-range option (exact below 2^24), or a compare split into
  two 16-bit halves.
- GpSimd `nisa.topk` (bf16, unstable) remains the tool for small-k top-k.
- Long rows: loop over rows and blocks instead of unrolling them (compile time grows with rows times blocks);
  skip the blocks that hold only padding; int32 keys (a two-word key). A sample sort may beat the HBM merge for rows far beyond 2^20.
