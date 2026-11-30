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

"""CPU checks of the KV-parallel walk plan against the golden mask of the KVP integration tests.

The golden of test_attention_kv_parallel_segmented_cte.py masks key k for the Q row at position q iff
q < k, with rank r holding the global blocks r, r + G, ... For every config of that file and every rank,
the walk must attend every visible key exactly once, run no mask only where every row of the group
sees every key, and skip no tile that holds a visible key. An offset sweep repeats the checks for
kvp_q_offset values the tests do not use.
"""

import collections
import functools
from typing import Any

import numpy as np
import pytest
from nkilib_src.nkilib.core.attention import attention_kv_parallel_plan as plan_mod
from nkilib_src.nkilib.core.attention.attention_cte import (
    AttnConfig,
    _kvp_tile_fully_masked,
    _kvp_tile_fully_visible,
)
from nkilib_src.nkilib.core.attention.attention_kv_parallel_plan import plan_kvp_walk

import test.integration.nkilib.core.attention.test_attention_kv_parallel_segmented_cte as kvp_test

_K_TILE = 512
_Q_GROUP_SIZE = 128
# Configs with at most this many mask elements per rank are compared with the dense mask on every row.
_DENSE_ROWS_LIMIT = 1 << 26

# Literals of test_kv_parallel_segmented_prefill_interleaved_fp8_packed.
_FP8_PACKED = {
    "group_size": 2,
    "q_heads_per_rank": 2,
    "seqlen": 512,
    "head_dim": 128,
    "block_size": 128,
    "seg_size": 512,
    "prior_tokens": 512,
    "num_global_blocks": 16,
    "lnc_degree": 2,
}
# Interleaved configs whose superchunk (512 rows) is shorter than one stride of G * block_size keys.
_SHORT_SUPERCHUNK_IDS = {"ilv_g8_qh1_lnc1_s512_h128_b128_seg512", "ilv_g8_qh1_lnc1_s512_h128_b128_seg512_prior512"}


def _kvp_test_configs():
    """Every config of the KVP integration test file, keyed by its parameter names."""
    cls = kvp_test.TestKVParallelSegmentedPrefill
    model_cls = kvp_test.TestKVParallelSegmentedPrefillModelConfigs
    sources = [
        (
            "contiguous",
            kvp_test._CONTIGUOUS_PARAM_NAMES,
            kvp_test._CONTIGUOUS_FAST_PARAMS + kvp_test._CONTIGUOUS_FULL_ONLY_PARAMS,
        ),
        (
            "interleaved",
            kvp_test._INTERLEAVED_PARAM_NAMES,
            kvp_test._INTERLEAVED_FAST_PARAMS + kvp_test._INTERLEAVED_FULL_ONLY_PARAMS,
        ),
        ("apc", cls._APC_PARAM_NAMES, cls._APC_FAST_PARAMS + cls._APC_FULL_ONLY_PARAMS),
        (
            "walk_shapes",
            kvp_test._INTERLEAVED_PARAM_NAMES,
            kvp_test._INTERLEAVED_WALK_FAST_PARAMS
            + kvp_test._INTERLEAVED_WALK_FULL_ONLY_PARAMS
            + kvp_test._INTERLEAVED_COVERAGE_PARAMS
            + kvp_test._INTERLEAVED_WALK_ONLY_PARAMS,
        ),
        ("unread_inputs", kvp_test._UNREAD_INPUT_PARAM_NAMES, kvp_test._UNREAD_INPUT_PARAMS),
        (
            "fp8_shapes",
            kvp_test._FP8_PACKED_PARAM_NAMES,
            kvp_test._FP8_PACKED_BAND_ONLY_PARAMS
            + kvp_test._FP8_PACKED_COVERAGE_PARAMS
            + kvp_test._FP8_PACKED_WALK_ONLY_PARAMS,
        ),
        ("apc_coverage", cls._APC_PARAM_NAMES, cls._APC_COVERAGE_PARAMS),
    ]
    configs: list[dict[str, Any]] = []
    for kind, names, params in sources:
        names = names.split(",")
        for p in params:
            # APC params may carry a trailing permute_blocks flag, which does not change the geometry.
            configs.append(dict(zip(names, p.values[: len(names)], strict=True), kind=kind, id=p.id))
    configs.append(dict(_FP8_PACKED, kind="apc", id="interleaved_fp8_packed"))
    for values, test_id in zip(model_cls._OPTIMAL_PARAMS, model_cls._OPTIMAL_IDS, strict=True):
        configs.append(dict(zip(model_cls._MODEL_PARAMS.split(","), values, strict=True), kind="model", id=test_id))
    for cfg in configs:
        cfg.setdefault("sliding_window", 0)
        cfg["kvp_group_size"] = 0 if cfg["kind"] == "contiguous" else cfg["group_size"]
    return configs


_CONFIGS = _kvp_test_configs()


def _local_kv_len(cfg):
    if cfg["kvp_group_size"] == 0:
        return cfg["seg_size"] * cfg["local_kv_multiplier"]
    return len(range(0, cfg["num_global_blocks"], cfg["group_size"])) * cfg["block_size"]


def _plan(group_size, kvp_group_size, block_size, seqlen, head_dim, seg_size, local_kv_len, heads_per_nc, **kw):
    return plan_kvp_walk(
        group_size,
        kvp_group_size,
        block_size,
        seqlen,
        head_dim,
        seg_size,
        local_kv_len,
        heads_per_nc,
        kw.get("sliding_window", 0),
        1,
        kw.get("platform", "trn2"),
    )


def _plan_config(cfg):
    heads_per_nc = cfg["q_heads_per_rank"] * cfg["group_size"] // cfg["lnc_degree"]
    return _plan(
        cfg["group_size"],
        cfg["kvp_group_size"],
        cfg["block_size"],
        cfg["seqlen"],
        cfg["head_dim"],
        cfg["seg_size"],
        _local_kv_len(cfg),
        heads_per_nc,
        sliding_window=cfg["sliding_window"],
    )


_WALK_CONFIGS = [cfg for cfg in _CONFIGS if _plan_config(cfg)[0] is not None]
_MODEL_CONFIGS = [cfg for cfg in _CONFIGS if cfg["kind"] == "model"]


def _key_positions(rank, group_size, block_size, num_blocks):
    """Global positions of the rank's local keys in local order (round-robin blocks, as the tests lay them out)."""
    blocks = rank + group_size * np.arange(num_blocks)
    return (blocks[:, None] * block_size + np.arange(block_size)).reshape(-1)


def _golden_counts(q_pos, key_pos, dense_rows):
    """Visible local keys of each Q row under the golden mask: key position <= row position.

    key_pos is increasing, so every row sees a prefix of the local keys; the dense mask of the tests
    confirms that on dense_rows.
    """
    assert (np.diff(key_pos) > 0).all()
    counts = np.searchsorted(key_pos, q_pos, side="right")
    local = np.arange(len(key_pos))
    for start in range(0, len(dense_rows), 2048):
        rows = dense_rows[start : start + 2048]
        causal_mask = q_pos[rows, None] < key_pos[None, :]
        assert np.array_equal(~causal_mask, local[None, :] < counts[rows, None])
    return counts


def _band_modes(plan):
    groups = plan.rows // _Q_GROUP_SIZE
    return np.array([[plan_mod._band_tile_mode(plan, g, k) for k in range(plan.band_tiles)] for g in range(groups)])


def _check_superchunk(plan, fr, counts, key_pos, modes, fails):
    """Check one superchunk of the walk against the golden counts of its rows; return the wasted pairs."""
    seg, groups = plan.seg_size, plan.rows // _Q_GROUP_SIZE
    fails["frontier_scalars"] += (fr["E"], fr["F"]) != (counts[0], counts[-1])
    tiling = (fr["a"] * seg + fr["b"] * (seg // 2), fr["lo_j"] + _K_TILE * fr["j"], fr["D"] + _K_TILE * plan.band_tiles)
    fails["regions_do_not_tile_0_to_T"] += tiling != (fr["lo_j"], fr["D"], fr["T"])
    fails["trip_counts"] += not (fr["a"] >= 0 and fr["b"] in (0, 1) and fr["j"] >= 0 and fr["D"] >= 0)
    fails["off_tile_edge"] += bool(fr["D"] % _K_TILE or fr["lo_j"] % _K_TILE)
    pruned = (fr["a"] and not plan.emit_main, fr["b"] and not plan.emit_tail, fr["j"] and not plan.emit_junction)
    fails["trip_in_pruned_loop"] += any(pruned)
    fails["visible_key_past_frontier"] += int((counts > fr["T"]).sum())
    fails["unmasked_key_not_visible"] += int((counts < fr["lo_j"]).sum())
    band_offset = fr["p0"] - int(key_pos[fr["D"]])
    fails["band_offset_outside_constants"] += not plan.vis_adj <= band_offset <= plan.skip_adj

    covered = np.minimum(counts, fr["lo_j"])
    for start in range(fr["lo_j"], fr["D"], _K_TILE):
        covered = covered + np.clip(counts - start, 0, _K_TILE)
    computed = groups * (fr["D"] // _K_TILE)
    group_counts = counts.reshape(groups, _Q_GROUP_SIZE)
    for k in range(plan.band_tiles):
        seen = np.clip(group_counts - (fr["D"] + _K_TILE * k), 0, _K_TILE)
        skip, plain = modes[:, k] == "skip", modes[:, k] == "plain"
        fails["skipped_tile_has_visible_key"] += int((skip & (seen > 0).any(1)).sum())
        fails["unmasked_tile_not_visible"] += int((plain & (seen < _K_TILE).any(1)).sum())
        covered = covered + (seen * ~skip[:, None]).reshape(-1)
        computed += int((~skip).sum())
    fails["coverage"] += int((covered != counts).sum())
    minimal = int(sum(-(-int(c) // _K_TILE) for c in group_counts[:, -1]))
    return computed - minimal


@functools.lru_cache(maxsize=None)
def _walk_report(group_size, block_size, seqlen, head_dim, seg_size, prior_tokens, num_global_blocks):
    """Failure counts and per (rank, superchunk) wasted pairs of one interleaved geometry."""
    local_kv_len = num_global_blocks // group_size * block_size
    plan, _ = _plan(group_size, group_size, block_size, seqlen, head_dim, seg_size, local_kv_len, 1)
    fails = collections.Counter()
    waste = []
    modes = _band_modes(plan)
    q_pos = prior_tokens + np.arange(seqlen)
    rows = np.arange(seqlen)
    if seqlen * local_kv_len > _DENSE_ROWS_LIMIT:
        rows = np.concatenate([rows[::_Q_GROUP_SIZE], rows[_Q_GROUP_SIZE - 1 :: _Q_GROUP_SIZE]])
    fails["cache_shorter_than_call"] += prior_tokens + seqlen > group_size * local_kv_len
    tiles = _K_TILE * np.arange(-(-local_kv_len // _K_TILE))
    for rank in range(group_size):
        key_pos = _key_positions(rank, group_size, block_size, num_global_blocks // group_size)
        counts = _golden_counts(q_pos, key_pos, rows)
        closed = np.array(
            [plan_mod._visible_local_keys(q + 1, rank, group_size, block_size, local_kv_len) for q in q_pos.tolist()]
        )
        fails["visible_local_keys_rows"] += int((closed != counts).sum())
        # Hidden and fully visible (Q group, K tile) pairs: closed form at the group's first and last
        # rows against the golden counts of all its rows.
        group_counts = counts.reshape(-1, _Q_GROUP_SIZE)
        hidden = group_counts.max(1)[:, None] <= tiles
        visible = group_counts.min(1)[:, None] >= tiles + _K_TILE
        fails["pair_hidden"] += int((hidden != (closed[_Q_GROUP_SIZE - 1 :: _Q_GROUP_SIZE, None] <= tiles)).sum())
        fails["pair_visible"] += int((visible != (closed[::_Q_GROUP_SIZE, None] >= tiles + _K_TILE)).sum())
        for sc in range(plan.num_superchunks):
            fr = plan_mod._superchunk_frontier(prior_tokens, sc, rank, plan)
            part = counts[sc * plan.rows : (sc + 1) * plan.rows]
            waste.append(_check_superchunk(plan, fr, part, key_pos, modes, fails))
    return {k: v for k, v in fails.items() if v}, waste


def _report_for(cfg):
    assert cfg["num_global_blocks"] % cfg["group_size"] == 0, "every rank must hold the same number of blocks"
    keys = ("group_size", "block_size", "seqlen", "head_dim", "seg_size", "prior_tokens", "num_global_blocks")
    return _walk_report(*(cfg[k] for k in keys))


def test_routing():
    """Contiguous KV, sliding windows and superchunks shorter than one stride take the chunked path, each with a
    reason; every other config of the KVP tests takes the walk."""
    chunked = {cfg["id"]: _plan_config(cfg)[1] for cfg in _CONFIGS if _plan_config(cfg)[0] is None}
    expected = {
        cfg["id"]
        for cfg in _CONFIGS
        if cfg["kind"] == "contiguous" or cfg["sliding_window"] > 0 or cfg["id"] in _SHORT_SUPERCHUNK_IDS
    }
    assert set(chunked) == expected, chunked
    assert all(chunked.values())


def test_model_configs():
    """Every model config takes the walk with skip_adj 0 and R = min(S, G * seg), and the resident window
    exactly when there is no prior and two superchunks."""
    if not _MODEL_CONFIGS:
        pytest.skip("model configs are not loaded (SKIP_MODEL_TESTS)")
    for cfg in _MODEL_CONFIGS:
        plan, why = _plan_config(cfg)
        assert plan is not None, (cfg["id"], why)
        assert plan.skip_adj == 0, cfg["id"]
        assert plan.rows == min(cfg["seqlen"], cfg["group_size"] * cfg["seg_size"])
        assert plan.resident_window == (cfg["prior_tokens"] == 0 and plan.num_superchunks == 2), cfg["id"]


@pytest.mark.parametrize("cfg", _WALK_CONFIGS, ids=[cfg["id"] for cfg in _WALK_CONFIGS])
def test_walk_matches_golden_mask(cfg):
    """Every rank and superchunk of the config: no failure against the golden mask."""
    fails, _ = _report_for(cfg)
    assert not fails, fails


def test_model_configs_compute_minimal_pairs():
    """On the model configs the walk runs only (Q group, K tile) pairs that hold a visible key, on every rank."""
    if not _MODEL_CONFIGS:
        pytest.skip("model configs are not loaded (SKIP_MODEL_TESTS)")
    for cfg in _MODEL_CONFIGS:
        _, waste = _report_for(cfg)
        assert set(waste) == {0}, (cfg["id"], waste)


def _frontier_trips(q0, sc, rank, plan):
    """Main, tail and junction trips of _superchunk_frontier for an array of offsets q0."""
    stride = plan.group_size * plan.block_size

    def keys_below(x):
        keys = plan.block_size * (x // stride) + np.clip(x % stride - rank * plan.block_size, 0, plan.block_size)
        return np.clip(keys, 0, plan.local_kv_len)

    p0 = q0 + sc * plan.rows
    top = np.minimum(-(-keys_below(p0 + plan.rows) // _K_TILE), -(-plan.local_kv_len // _K_TILE)) * _K_TILE
    band = top - _K_TILE * plan.band_tiles
    deep = _K_TILE * (np.minimum(band, keys_below(p0 + 1)) // _K_TILE)
    main = deep // plan.seg_size
    tail = (deep - main * plan.seg_size) // (plan.seg_size // 2)
    return main, tail, (band - main * plan.seg_size - tail * (plan.seg_size // 2)) // _K_TILE


def _walk_shapes():
    """One plan per walk geometry of the test configs (head_dim only changes the superchunk rows)."""
    shapes = {}
    for cfg in _WALK_CONFIGS:
        plan, _ = _plan_config(cfg)
        key = (plan.group_size, plan.block_size, plan.seq_len, plan.seg_size, plan.local_kv_len, plan.rows)
        shapes.setdefault(key, plan)
    return list(shapes.values())


_WALK_SHAPES = _walk_shapes()


@pytest.mark.parametrize(
    "plan",
    _WALK_SHAPES,
    ids=[
        f"g{p.group_size}_b{p.block_size}_s{p.seq_len}_seg{p.seg_size}_kv{p.local_kv_len}_r{p.rows}"
        for p in _WALK_SHAPES
    ],
)
def test_deep_loops_match_every_valid_offset(plan):
    """A deep loop is emitted iff some valid kvp_q_offset (cache covers the call) and rank give it a trip."""
    q0 = np.arange(plan.group_size * plan.local_kv_len - plan.seq_len + 1)
    found = np.zeros(3, dtype=bool)
    for rank in range(plan.group_size):
        for sc in range(plan.num_superchunks):
            trips = np.stack(_frontier_trips(q0, sc, rank, plan))
            for q in q0[::97].tolist() + [int(q0[-1])]:
                fr = plan_mod._superchunk_frontier(q, sc, rank, plan)
                assert (fr["a"], fr["b"], fr["j"]) == tuple(trips[:, q]), (q, sc, rank)
            found |= (trips > 0).any(1)
    assert (plan.emit_main, plan.emit_tail, plan.emit_junction) == tuple(found)


def test_band_skip_matches_inner_kernel():
    """The plan's band skip equals the inner kernel's trace-time skip with kvp_skip_adj = skip_adj."""
    for plan in _WALK_SHAPES:
        ac = AttnConfig(kvp_skip_adj=plan.skip_adj, kvp_group_size=plan.group_size, block_size=plan.block_size)
        modes = _band_modes(plan)
        for g in range(plan.rows // _Q_GROUP_SIZE):
            for k in range(plan.band_tiles):
                assert (modes[g, k] == "skip") == _kvp_tile_fully_masked(g, _K_TILE * k, ac), (plan, g, k)


def test_band_no_mask_matches_inner_kernel():
    """The plan's unmasked band tiles equal the inner kernel's check with kvp_vis_adj = vis_adj."""
    for plan in _WALK_SHAPES:
        ac = AttnConfig(
            use_swa=False, kvp_group_size=plan.group_size, block_size=plan.block_size, kvp_vis_adj=plan.vis_adj
        )
        modes = _band_modes(plan)
        for g in range(plan.rows // _Q_GROUP_SIZE):
            for k in range(plan.band_tiles):
                if modes[g, k] != "skip":
                    plain = _kvp_tile_fully_visible(g, _K_TILE * k + _K_TILE - 1, ac)
                    assert (modes[g, k] == "plain") == plain, (plan, g, k)


# (group_size, block_size, seqlen, head_dim, seg_size, local_kv_len, heads_per_nc): model shapes with
# a cache 16384 keys longer than their configs, so that many offsets are valid, and small shapes (the last one
# in three superchunks).
_SWEEP_SHAPES = [
    (4, 16, 32768, 128, 4096, 22528, 8),
    (4, 16, 32768, 128, 4096, 24576, 8),
    (2, 16, 16384, 128, 4096, 86016, 2),
    (2, 16, 8192, 64, 4096, 20480, 2),
    (4, 16, 16384, 64, 4096, 20480, 2),
    (4, 128, 512, 128, 512, 2048, 4),
    (4, 16, 512, 128, 512, 2048, 4),
    (2, 64, 2048, 128, 1024, 4096, 4),
    (4, 32, 1024, 128, 512, 1024, 4),
    (8, 16, 2048, 128, 2048, 2048, 1),
    (4, 16, 4096, 128, 2048, 3072, 4),
    (2, 128, 4096, 64, 4096, 8192, 2),
    (2, 64, 3072, 128, 512, 2048, 2),
]


def _sweep_offsets(group_size, block_size, seqlen, seg_size, local_kv_len, rng):
    last = group_size * local_kv_len - seqlen
    period = _K_TILE * group_size
    step = 1 if seqlen <= 1024 else (3 if seqlen <= 4096 else period // 16)
    stride = group_size * block_size
    edges = [block_size - 1, block_size, stride - 1, stride, stride + 1, period - 1, period + block_size]
    edges += [group_size * seg_size - 1, group_size * seg_size, last - 1, last]
    offsets = set(range(0, min(last, period) + 1, step)) | set(rng.integers(0, last + 1, size=16).tolist())
    return sorted(q0 for q0 in offsets | set(edges) if 0 <= q0 <= last)


@pytest.mark.parametrize(
    "shape", _SWEEP_SHAPES, ids=["g{}_b{}_s{}_h{}_seg{}_kv{}_hpn{}".format(*s) for s in _SWEEP_SHAPES]
)
def test_offset_sweep(shape):
    """Arbitrary kvp_q_offset values on every rank: no failure against the causal mask."""
    group_size, block_size, seqlen, head_dim, seg_size, local_kv_len, heads_per_nc = shape
    plan, why = _plan(group_size, group_size, block_size, seqlen, head_dim, seg_size, local_kv_len, heads_per_nc)
    assert plan is not None, why
    rng = np.random.default_rng(seqlen + local_kv_len)
    modes = _band_modes(plan)
    fails = collections.Counter()
    key_pos = [_key_positions(r, group_size, block_size, local_kv_len // block_size) for r in range(group_size)]
    for q0 in _sweep_offsets(group_size, block_size, seqlen, seg_size, local_kv_len, rng):
        q_pos = q0 + np.arange(seqlen)
        for rank in range(group_size):
            counts = np.searchsorted(key_pos[rank], q_pos, side="right")
            for sc in range(plan.num_superchunks):
                fr = plan_mod._superchunk_frontier(q0, sc, rank, plan)
                part = counts[sc * plan.rows : (sc + 1) * plan.rows]
                _check_superchunk(plan, fr, part, key_pos[rank], modes, fails)
    assert not {k: v for k, v in fails.items() if v}


_QWEN_SHAPE = {"group_size": 4, "kvp_group_size": 4, "block_size": 16, "seqlen": 32768, "head_dim": 128}
_QWEN_SHAPE.update(seg_size=4096, local_kv_len=22528, heads_per_nc=8)


def test_routing_rules_outside_the_test_shapes():
    """Shapes that no KVP test has take the chunked path with a reason."""
    assert _plan(**_QWEN_SHAPE)[0] is not None
    cases = [
        {"seg_size": 1536},  # a tail trip of 768 keys is not whole K tiles
        {"block_size": 1024},
        {"group_size": 3, "kvp_group_size": 3},
        {"local_kv_len": 4096},  # 16384 keys in the cache for 32768 Q rows
    ]
    for case in cases:
        plan, why = _plan(**{**_QWEN_SHAPE, **case})
        assert plan is None and why, case
    # An odd superchunk count takes the walk: each superchunk sends half of its rows to each exchange part.
    assert _plan(**{**_QWEN_SHAPE, "seqlen": 49152, "local_kv_len": 32768})[0].num_superchunks == 3
    # Two KV heads: heads 0 to 3 of a core read KV head 0, heads 4 to 7 KV head 1.
    plan, why = plan_kvp_walk(4, 4, 16, 32768, 128, 4096, 22528, 8, 0, 2, "trn2")
    assert plan is None and why


def test_wide_heads_take_the_chunked_path():
    """head_dim above 128 takes the chunked path; 64 and 128 take the walk."""
    for head_dim in (192, 256):
        plan, why = _plan(**{**_QWEN_SHAPE, "head_dim": head_dim})
        assert plan is None and "head_dim" in why, head_dim
    for head_dim in (64, 128):
        assert _plan(**{**_QWEN_SHAPE, "head_dim": head_dim})[0] is not None, head_dim


def test_wide_passes_take_the_chunked_path():
    """Passes wider than 8 K tiles (seg_size 8192) need more scratch than the SBUF estimate counts, so they take
    the chunked path."""
    # (group_size, block_size, seqlen, head_dim, seg_size, local_kv_len, heads_per_nc): 16-tile deep trips,
    # a 16-tile band with deep trips, and a 16-tile band alone.
    wide = [(4, 16, 32768, 128, 8192, 16384, 8), (2, 16, 16384, 64, 8192, 16384, 2), (2, 16, 16384, 128, 8192, 8192, 2)]
    for group_size, block_size, seqlen, head_dim, seg_size, local_kv_len, heads_per_nc in wide:
        plan, why = _plan(group_size, group_size, block_size, seqlen, head_dim, seg_size, local_kv_len, heads_per_nc)
        assert plan is None and "K tiles" in why, (seqlen, seg_size, why)
        # At seg_size 4096 the widest pass is 8 K tiles and the same caches take the walk.
        plan, why = _plan(group_size, group_size, block_size, seqlen, head_dim, 4096, local_kv_len, heads_per_nc)
        assert plan is not None, (seqlen, why)


def test_superchunk_rows_halve_for_large_groups():
    """At G 8 and seg_size 4096 one superchunk of G * seg rows would need 128 KiB of fp32 o per partition."""
    plan, _ = _plan(8, 8, 16, 32768, 128, 4096, 8192, 8)
    assert (plan.rows, plan.num_superchunks, plan.band_tiles, plan.skip_adj) == (16384, 2, 4, 0)


def test_resident_window():
    """The resident window takes no-prior caches only."""
    no_prior_cache = (4, 4, 16, 32768, 128, 4096, 8192, 8)
    prior_cache = (4, 4, 16, 32768, 128, 4096, 10240, 8)
    assert _plan(*no_prior_cache)[0].resident_window and not _plan(*prior_cache)[0].resident_window
