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
"""attention_cte's K / V load plans (grouped dma_copy runs, rank-blocked K copies, token-major V rows), the
descriptor generation of its Q loads and output writes, and mask routing (prior_full, fully visible tiles of
strided context parallelism), checked on the host."""

import random
from itertools import pairwise
from types import SimpleNamespace

import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
from nkilib_src.nkilib.core.attention.attention_cte import (
    _K_LOAD_GROUP_TILES,
    _K_TILE_SIZE,
    _Q_GROUP_SIZE,
    _STATIC_IO_MIN_COPIES,
    _V_LOAD_GROUP_TILES,
    _V_TILE_SIZE,
    _io_dge_mode,
    _k_blocks_pieces,
    _k_load_grouped,
    _k_tile_mask_branch,
    _k_tiles_in_one_tensor,
    _kv_load_grouping_pays,
    _kv_load_runs,
    _prior_needs_mask,
    _row_max_on_scalar,
    _strided_cp_tile_fully_visible,
    _v_key_rows,
    _v_load_grouped,
)

PRIOR, ACTIVE = True, False  # a tile's is_prior: the source tensor is the prior, else the active keys


def _section_tiles(seqlen_prior, seqlen_active, tile_size, num_tiles, section_offset=0):
    """The per-tile entries the kernel builds for one section: prior keys, 512-aligned padding, active keys."""
    prior_padded = -(-seqlen_prior // _K_TILE_SIZE) * _K_TILE_SIZE if seqlen_prior else 0
    tiles = []
    for tile in range(num_tiles):
        start = section_offset + tile * tile_size
        if start >= prior_padded:
            src, seqlen, offset = ACTIVE, seqlen_active, start - prior_padded
        else:
            src, seqlen, offset = PRIOR, seqlen_prior, start
        valid = min(seqlen - offset, tile_size)
        tiles.append((src, offset, valid, tile_size) if valid > 0 else None)
    return tiles


def _check_runs(tiles, runs, max_group):
    """Every tile with keys is in exactly one run, in order; multi-tile runs are full, one source, contiguous."""
    flat = [idx for run in runs for idx in run]
    assert flat == [idx for idx, tile in enumerate(tiles) if tile is not None]
    for run in runs:
        assert 1 <= len(run) <= max_group
        assert run == list(range(run[0], run[0] + len(run)))
        if len(run) > 1:
            for prev, cur in pairwise(run):
                src_p, off_p, valid_p, size_p = tiles[prev]
                src_c, off_c, valid_c, size_c = tiles[cur]
                assert valid_p == size_p and valid_c == size_c
                assert src_p == src_c and off_p + size_p == off_c


@pytest.mark.parametrize(
    "tile_size, seqlen_prior, seqlen_active, num_tiles, max_group, expected",
    [
        # one 4320-key chunk: 9 K tiles (the last one 224 keys)
        (_K_TILE_SIZE, 0, 4320, 9, 4, [[0, 1, 2, 3], [4, 5, 6, 7], [8]]),
        # the same chunk as 34 V tiles (the last one 96 keys)
        (_V_TILE_SIZE, 0, 4320, 34, 8, [list(range(i, i + 8)) for i in range(0, 32, 8)] + [[32], [33]]),
        # prior 4320 + active 4320: the runs stop at the prior's partial tile and at the 512-aligned padding
        (_K_TILE_SIZE, 4320, 4320, 18, 4, [[0, 1, 2, 3], [4, 5, 6, 7], [8], [9, 10, 11, 12], [13, 14, 15, 16], [17]]),
        (
            _V_TILE_SIZE,
            4320,
            4320,
            70,
            8,
            [list(range(i, i + 8)) for i in range(0, 32, 8)]
            + [[32], [33]]
            + [list(range(i, i + 8)) for i in range(36, 68, 8)]
            + [[68], [69]],
        ),
        # one group per tile
        (_K_TILE_SIZE, 0, 2048, 4, 1, [[0], [1], [2], [3]]),
        # nothing to load
        (_K_TILE_SIZE, 0, 0, 3, 4, []),
    ],
)
def test_kv_load_runs(tile_size, seqlen_prior, seqlen_active, num_tiles, max_group, expected):
    tiles = _section_tiles(seqlen_prior, seqlen_active, tile_size, num_tiles)
    runs = _kv_load_runs(tiles, max_group)
    assert runs == expected
    _check_runs(tiles, runs, max_group)


def test_kv_load_runs_partial_tile_is_alone():
    """A partial tile ends a run and is never extended, even by a contiguous full tile."""
    tiles = [(ACTIVE, 0, 512, 512), (ACTIVE, 512, 100, 512), (ACTIVE, 612, 512, 512), (ACTIVE, 1124, 512, 512)]
    assert _kv_load_runs(tiles, 4) == [[0], [1], [2, 3]]


def test_kv_load_runs_needs_contiguous_offsets():
    tiles = [(ACTIVE, 0, 128, 128), (ACTIVE, 256, 128, 128), (ACTIVE, 384, 128, 128)]
    assert _kv_load_runs(tiles, 8) == [[0], [1, 2]]


def test_kv_load_runs_needs_one_source():
    tiles = [(PRIOR, 0, 128, 128), (ACTIVE, 128, 128, 128)]
    assert _kv_load_runs(tiles, 8) == [[0], [1]]


@pytest.mark.parametrize("seed", range(20))
def test_kv_load_runs_random_sections(seed):
    """Random prefix-caching sections and flash-attention section offsets, both tile sizes."""
    rng = random.Random(seed)
    for tile_size, max_group in ((_K_TILE_SIZE, _K_LOAD_GROUP_TILES), (_V_TILE_SIZE, _V_LOAD_GROUP_TILES)):
        seqlen_prior = rng.choice([0, rng.randint(1, 20000)])
        seqlen_active = rng.randint(1, 20000)
        section_len = 8192
        section_offset = rng.randrange(0, seqlen_prior + seqlen_active + 1, section_len)
        tiles = _section_tiles(seqlen_prior, seqlen_active, tile_size, section_len // tile_size, section_offset)
        runs = _kv_load_runs(tiles, max_group)
        _check_runs(tiles, runs, max_group)
        # no two adjacent runs could have been one: the second starts a new source, a gap, or a partial tile
        for prev, cur in pairwise(runs):
            if cur[0] != prev[-1] + 1 or len(prev) == max_group:
                continue
            a, b = tiles[prev[-1]], tiles[cur[0]]
            assert not (a[2] == a[3] and b[2] == b[3] and a[0] == b[0] and a[1] + a[3] == b[1])


def _call(
    causal_mask,
    seqlen_q,
    tp_k=False,
    tp_out=False,
    num_d_tiles=1,
    num_d_tiles_free_dim=1,
    num_d_tiles_v=1,
    k_offset=None,
    use_cp=False,
    cp_strided_q_slicing=False,
    use_swa=False,
    shard_grp_count=None,
):
    """The AttnConfig, AttnTileParams and buffer fields the load-plan predicates read (128 queries per group).
    Contiguous slicing turns off causal compute skipping, as _compute_tile_parameters does; shard_grp_count is the
    query groups of a head split across the two cores (seqlen sharding), all of them by default."""
    ac = SimpleNamespace(
        causal_mask=causal_mask,
        tp_k=tp_k,
        tp_out=tp_out,
        use_cp=use_cp,
        cp_strided_q_slicing=cp_strided_q_slicing,
        use_swa=use_swa,
    )
    num_grps = -(-seqlen_q // 128)
    atp = SimpleNamespace(
        num_grps=num_grps,
        is_causal=causal_mask and not (use_cp and not cp_strided_q_slicing),
        shard_grp_count=num_grps if shard_grp_count is None else shard_grp_count,
        num_d_tiles=num_d_tiles,
        num_d_tiles_free_dim=num_d_tiles_free_dim,
        num_d_tiles_v=num_d_tiles_v,
    )
    bufs = SimpleNamespace(k_offset_sb_u32=k_offset)
    return ac, atp, bufs


@pytest.fixture
def nc_version(monkeypatch):
    """The NeuronCore version the load-plan predicates read (a traced kernel's target), trn2's unless set."""

    def set_version(version):
        monkeypatch.setattr(nisa, "get_nc_version", lambda: version)

    set_version(nisa.nc_version.gen3)
    return set_version


@pytest.mark.parametrize(
    "causal_mask, seqlen_q, grouped",
    [
        (False, 384, True),
        (False, 8192, True),
        (True, 2048, True),
        (True, 3072, True),  # 24 query groups
        (True, 3200, False),  # 25 query groups
        (True, 4096, False),
    ],
)
def test_kv_load_grouping_routing(nc_version, causal_mask, seqlen_q, grouped):
    """Causal calls with more than 24 query groups keep one copy per K / V tile."""
    ac, atp, bufs = _call(causal_mask, seqlen_q)
    assert _kv_load_grouping_pays(ac, atp) is grouped
    assert _k_load_grouped(ac, atp, bufs) is grouped
    assert _v_load_grouped(ac, atp, bufs) is grouped
    assert _k_tiles_in_one_tensor(ac, atp, bufs)  # the K layout itself does not depend on the routing


@pytest.mark.parametrize(
    "fields, k_grouped, v_grouped",
    [
        ({"tp_k": True}, False, True),
        ({"tp_out": True}, True, False),  # tp_out V loads group only up to 16 query groups (32 here)
        ({"num_d_tiles": 2}, False, True),
        ({"num_d_tiles_free_dim": 2}, True, False),
        ({"k_offset": object()}, False, False),  # runtime load offset (context parallelism with a sliding window)
    ],
)
def test_kv_load_grouping_needs_plain_layouts(nc_version, fields, k_grouped, v_grouped):
    ac, atp, bufs = _call(False, 4096, **fields)
    assert _k_load_grouped(ac, atp, bufs) is k_grouped
    assert _v_load_grouped(ac, atp, bufs) is v_grouped


@pytest.mark.parametrize(
    "use_swa, use_cp, cp_strided_q_slicing, seqlen_q, grouped",
    [
        (True, True, True, 2048, True),
        (True, True, True, 4096, True),  # 32 query groups: with a window, strided CP groups at any count
        (True, True, True, 16384, True),
        (False, True, True, 3072, True),  # without a window, strided CP keeps the 24-group rule
        (False, True, True, 4096, False),
        (True, True, False, 4096, False),  # contiguous slicing with a window keeps the 24-group rule
        (False, True, False, 4096, False),  # and so does contiguous slicing without one
        (True, False, False, 4096, False),  # no CP with a window: the 24-group rule
    ],
)
def test_kv_load_grouping_strided_cp(nc_version, use_swa, use_cp, cp_strided_q_slicing, seqlen_q, grouped):
    """Causal calls with strided context parallelism and a sliding window group their K / V loads at any number
    of query groups; without a window they follow the 24-group rule (tp_out V: test_v_load_grouping_tp_out)."""
    ac, atp, bufs = _call(True, seqlen_q, use_cp=use_cp, cp_strided_q_slicing=cp_strided_q_slicing, use_swa=use_swa)
    assert _kv_load_grouping_pays(ac, atp) is grouped
    assert _k_load_grouped(ac, atp, bufs) is grouped
    assert _v_load_grouped(ac, atp, bufs) is grouped


@pytest.mark.parametrize(
    "seqlen_q, use_swa, fields, grouped",
    [
        (2048, False, {}, True),  # 16 query groups
        (2048, False, {"shard_grp_count": 10}, True),  # a head split across the two cores too
        (2560, False, {}, False),  # 20 query groups: without a window only up to 16
        (3072, False, {}, False),
        (2560, True, {}, True),  # with a window at any count
        (16384, True, {}, True),
        (2048, False, {"num_d_tiles_v": 2}, False),  # d_v > 128: two V tiles of d_v with tp_out
        (2048, False, {"tp_k": True}, False),  # K by DMA transpose per tile: V does not group either
        (16384, True, {"tp_k": True}, False),
    ],
)
def test_v_load_grouping_tp_out(nc_version, seqlen_q, use_swa, fields, grouped):
    """With tp_out and K given as (bs, d, seqlen), strided context parallelism groups the V loads when d_v is one
    tile of 128: with a sliding window at any number of query groups, without one up to 16."""
    ac, atp, bufs = _call(
        True, seqlen_q, tp_out=True, use_cp=True, cp_strided_q_slicing=True, use_swa=use_swa, **fields
    )
    assert _v_load_grouped(ac, atp, bufs) is grouped


@pytest.mark.parametrize(
    "causal_mask, seqlen_q, fields, grouped",
    [
        (False, 256, {}, True),  # every query group computes over every K tile
        (False, 2048, {}, True),  # 16 query groups
        (False, 2560, {}, False),  # 20 query groups: only strided CP with a window groups above 16
        (False, 1024, {"shard_grp_count": 4}, False),  # a head split across the two cores, 4 query groups here
        (False, 1280, {"shard_grp_count": 5}, True),  # and from 5 query groups on the core it groups
        (False, 1024, {"tp_k": True}, False),  # K by DMA transpose per tile: V does not group either
        (False, 1024, {"num_d_tiles_v": 2}, False),  # d_v > 128: two V tiles of d_v with tp_out
        (True, 256, {}, False),  # causal: the first query groups need only the first V tiles
        (True, 2048, {}, False),
        (True, 2048, {"use_swa": True}, False),
    ],
)
def test_v_load_grouping_tp_out_without_cp(nc_version, causal_mask, seqlen_q, fields, grouped):
    """Without context parallelism, tp_out V loads group only where every query group computes over every K tile
    (no causal mask), with K given as (bs, d, seqlen) and up to 16 query groups; a head split across the two cores
    groups on a core with at least 5 of its query groups."""
    ac, atp, bufs = _call(causal_mask, seqlen_q, tp_out=True, **fields)
    assert _v_load_grouped(ac, atp, bufs) is grouped


@pytest.mark.parametrize(
    "seqlen_q, fields, grouped",
    [
        (2048, {}, True),  # the mask is applied at run time: every query group computes over every K tile
        (2560, {}, False),  # 20 query groups
        (1024, {"shard_grp_count": 4}, False),  # a head split across the two cores, 4 query groups here
        (2048, {"shard_grp_count": 8}, True),
        (2048, {"tp_k": True}, False),
        (2048, {"use_swa": True, "k_offset": object()}, False),  # a window: K / V loads at a runtime offset
    ],
)
def test_v_load_grouping_tp_out_contiguous_cp(nc_version, seqlen_q, fields, grouped):
    """Contiguous slicing turns off causal compute skipping, so its tp_out V loads group like those of a call
    without a causal mask."""
    ac, atp, bufs = _call(True, seqlen_q, tp_out=True, use_cp=True, **fields)
    assert _v_load_grouped(ac, atp, bufs) is grouped


@pytest.mark.parametrize("version", [nisa.nc_version.gen2, nisa.nc_version.gen4])
def test_kv_load_grouping_is_trn2_only(nc_version, version):
    """Other targets (trn1, trn3) keep one copy per K / V tile: the grouping was measured on trn2 only. The K
    tiles' layout does not depend on it, so k_blocks still finds them in one tensor."""
    nc_version(version)
    for causal_mask, seqlen_q, strided_cp in ((False, 384, False), (True, 2048, False), (True, 4096, True)):
        ac, atp, bufs = _call(
            causal_mask, seqlen_q, use_cp=strided_cp, cp_strided_q_slicing=strided_cp, use_swa=strided_cp
        )
        assert not _kv_load_grouping_pays(ac, atp)
        assert not _k_load_grouped(ac, atp, bufs)
        assert not _v_load_grouped(ac, atp, bufs)
        assert _k_tiles_in_one_tensor(ac, atp, bufs)


def _window_args(
    use_swa,
    sliding_window,
    cp_deg=1,
    strided=False,
    kvp_group_size=0,
    prior=False,
    packed=False,
    dtype=nl.bfloat16,
    tp_q=False,
    tp_k=False,
    tp_out=True,
    num_grps=64,
    grps_per_load=8,
    num_d_tiles=1,
):
    """The AttnConfig and AttnTileParams fields the Q-load and output-write descriptor choice reads; by default a
    bf16 call whose K and Q loads are dma_copy and whose core computes 64 query groups of the head."""
    ac = SimpleNamespace(
        use_swa=use_swa,
        sliding_window=sliding_window,
        use_cp=cp_deg > 1,
        cp_strided_q_slicing=strided,
        global_cp_deg=cp_deg,
        kvp_group_size=kvp_group_size,
        is_prefix_caching=prior,
        is_sequence_packed=packed,
        dtype=dtype,
        tp_q=tp_q,
        tp_k=tp_k,
        tp_out=tp_out,
    )
    atp = SimpleNamespace(
        shard_grp_count=num_grps,
        num_q_grps_per_load=grps_per_load,
        num_d_tiles=num_d_tiles,
        num_d_tiles_v=num_d_tiles,
        num_d_tiles_free_dim=1,
    )
    return ac, atp


@pytest.mark.parametrize(
    "use_swa, sliding_window, cp_deg, strided, static",
    [
        (True, 128, 1, False, True),  # a query group sees 255 keys
        (True, 2 * _K_TILE_SIZE - (_Q_GROUP_SIZE - 1), 1, False, True),  # exactly two K tiles
        (True, 2 * _K_TILE_SIZE - (_Q_GROUP_SIZE - 1) + 1, 1, False, False),
        (True, 1024, 1, False, False),
        (True, 128, 2, True, True),  # strided context parallelism: 382 keys
        (True, 128, 4, True, True),  # 636 keys
        (True, 128, 8, True, False),  # 1144 keys
        (True, 128, 16, True, False),
        (True, 128, 8, False, True),  # contiguous slicing: a group's rows are consecutive positions
        (False, 0, 1, False, False),
        (False, 0, 4, True, False),
    ],
)
def test_io_dge_mode_routing(nc_version, use_swa, sliding_window, cp_deg, strided, static):
    """The Q loads and output writes take runtime-written descriptors (dge_mode none) only when a sliding window
    keeps the keys of a query group within two K tiles, and only on trn2; other calls keep the default descriptor
    generation."""
    ac, atp = _window_args(use_swa, sliding_window, cp_deg, strided)
    assert _io_dge_mode(ac, atp) == (nisa.dge_mode.none if static else nisa.dge_mode.unknown)
    for version in (nisa.nc_version.gen2, nisa.nc_version.gen4):
        nc_version(version)
        assert _io_dge_mode(ac, atp) == nisa.dge_mode.unknown


def test_io_dge_mode_interleaved_kv_keeps_the_default(nc_version):
    """Interleaved KV (kv-parallel) calls keep the default descriptor generation, even with a 128-key window."""
    assert _io_dge_mode(*_window_args(True, 128, kvp_group_size=4)) == nisa.dge_mode.unknown


def test_io_dge_mode_prior_and_packing_keep_the_default(nc_version):
    """Calls with a prior (prefix caching) and sequence-packed calls keep the default descriptor generation, even
    with a 128-key window and K and Q loaded by DMA transposes."""
    for kwargs in ({"prior": True}, {"packed": True}):
        assert _io_dge_mode(*_window_args(True, 128, **kwargs)) == nisa.dge_mode.unknown
        assert _io_dge_mode(*_window_args(True, 128, tp_q=True, tp_k=True, **kwargs)) == nisa.dge_mode.unknown


@pytest.mark.parametrize(
    "kwargs, static",
    [
        ({"tp_q": True}, False),  # Q by DMA transposes: only the output writes would change
        ({"tp_q": True, "tp_k": True}, False),
        ({"tp_q": True, "grps_per_load": 1}, True),  # a head split across the cores: Q by dma_copy and a PE transpose
        ({}, True),  # Q given as (bs, d, seqlen)
        ({"tp_k": True}, True),
    ],
)
def test_io_dge_mode_fp32(nc_version, kwargs, static):
    """fp32 calls whose Q loads are DMA transposes keep the default descriptor generation; other fp32 calls follow
    the bf16 rules."""
    ac, atp = _window_args(True, 128, dtype=nl.float32, **kwargs)
    assert _io_dge_mode(ac, atp) == (nisa.dge_mode.none if static else nisa.dge_mode.unknown)
    ac, atp = _window_args(True, 128, **kwargs)
    assert _io_dge_mode(ac, atp) == nisa.dge_mode.none


@pytest.mark.parametrize(
    "kwargs, static",
    [
        # K and Q by dma_copy: at least _STATIC_IO_MIN_COPIES Q loads and output writes for the head on this core
        ({"num_grps": 14}, True),  # 2 packed Q loads + 14 output writes
        ({"num_grps": 13}, False),  # 2 + 13
        ({"num_grps": 8, "grps_per_load": 1}, True),  # a head split across the cores: one Q load per query group
        ({"num_grps": 7, "grps_per_load": 1}, False),
        ({"num_grps": 7, "grps_per_load": 1, "num_d_tiles": 2}, True),  # two head-dim tiles: 14 Q loads + 14 writes
        ({"num_grps": 7, "grps_per_load": 1, "tp_q": True}, False),  # tp_q, one group per load: dma_copy
        # K or Q by DMA transposes, which already use static descriptors: any count
        ({"num_grps": 2, "grps_per_load": 2, "tp_q": True}, True),
        ({"num_grps": 2, "grps_per_load": 1, "tp_k": True}, True),
        ({"num_grps": 2, "grps_per_load": 1, "tp_k": True, "cp_deg": 2, "strided": True}, True),
        # contiguous slicing loads K from a run-time offset, so its K loads are not DMA transposes
        ({"num_grps": 2, "grps_per_load": 1, "tp_k": True, "cp_deg": 8}, False),
        ({"num_grps": 8, "grps_per_load": 1, "tp_k": True, "cp_deg": 8}, True),
    ],
)
def test_io_dge_mode_copies(nc_version, kwargs, static):
    """A call whose K and Q loads are not DMA transposes takes static descriptors only when one core issues at least
    _STATIC_IO_MIN_COPIES Q loads and output writes for the head (the descriptors bring its first static HBM queue);
    a call that loads K or Q by DMA transposes takes them at any count."""
    assert _STATIC_IO_MIN_COPIES == 16
    ac, atp = _window_args(True, 128, **kwargs)
    assert _io_dge_mode(ac, atp) == (nisa.dge_mode.none if static else nisa.dge_mode.unknown)


def _apply_pieces(pieces, seg_start, seg_len, k_blocks, sec_start, sec_len):
    """Section columns -> the segment key each copy writes there (None where nothing is written)."""
    lb = seg_len // k_blocks
    cols = [None] * sec_len
    for block, num_blocks, key, length, column in pieces:
        assert num_blocks == 1 or (key == 0 and length == lb)
        for b in range(num_blocks):
            for j in range(length):
                c = column + b * lb + j
                assert 0 <= c < sec_len and cols[c] is None, "copies overlap or leave the section"
                # memory order: block (block + b), key (key + j) of it = logical key (block + b) * lb + key + j
                cols[c] = seg_start + (block + b) * lb + key + j
    return cols


@pytest.mark.parametrize(
    "seg_start, seg_len, k_blocks, sec_start, sec_len, expected",
    [
        # 16 rank blocks of 270 keys in one section: one copy of all blocks
        (0, 4320, 16, 0, 8192, [(0, 16, 0, 270, 0)]),
        # the active chunk after a 4608-key (512-aligned) prior, split by the 8192-key flash sections
        (4608, 4320, 16, 0, 8192, [(0, 13, 0, 270, 4608), (13, 1, 0, 74, 8118)]),
        (4608, 4320, 16, 8192, 8192, [(13, 1, 74, 196, 0), (14, 2, 0, 270, 196)]),
        # one block only, partly
        (0, 1024, 4, 300, 100, [(1, 1, 44, 100, 0)]),
        # a section that starts inside one block and ends inside the next, no whole block between them
        (0, 18000, 3, 8192, 8192, [(1, 1, 2192, 3808, 0), (2, 1, 0, 4384, 3808)]),
        # the segment ends before the section
        (0, 4320, 16, 8192, 8192, []),
    ],
)
def test_k_blocks_pieces(seg_start, seg_len, k_blocks, sec_start, sec_len, expected):
    pieces = _k_blocks_pieces(seg_start, seg_len, k_blocks, sec_start, sec_len)
    assert pieces == expected
    cols = _apply_pieces(pieces, seg_start, seg_len, k_blocks, sec_start, sec_len)
    lo, hi = max(seg_start, sec_start), min(seg_start + seg_len, sec_start + sec_len)
    assert cols == [sec_start + c if lo <= sec_start + c < hi else None for c in range(sec_len)]


@pytest.mark.parametrize("seed", range(50))
def test_k_blocks_pieces_random(seed):
    """Every key of the segment inside the section lands in its own column, once, in at most three copies."""
    rng = random.Random(seed)
    k_blocks = rng.choice([2, 4, 8, 16, 32])
    seg_len = k_blocks * rng.randint(1, 600)
    seg_start = rng.choice([0, _K_TILE_SIZE * rng.randint(1, 20)])
    sec_len = rng.choice([_K_TILE_SIZE * rng.randint(1, 20), 8192])
    sec_start = rng.randrange(0, seg_start + seg_len + sec_len, 512)
    pieces = _k_blocks_pieces(seg_start, seg_len, k_blocks, sec_start, sec_len)
    assert len(pieces) <= 3
    cols = _apply_pieces(pieces, seg_start, seg_len, k_blocks, sec_start, sec_len)
    lo, hi = max(seg_start, sec_start), min(seg_start + seg_len, sec_start + sec_len)
    assert cols == [sec_start + c if lo <= sec_start + c < hi else None for c in range(sec_len)]


@pytest.mark.parametrize("token_major", [False, True])
@pytest.mark.parametrize("bs_kv, seqlen, d", [(10, 4320, 128), (2, 4096, 64), (1, 2048, 128)])
def test_v_key_rows(bs_kv, seqlen, d, token_major):
    """offset + j * row is where key seqlen_offset + j of head batch_id starts, in either V memory layout."""
    plain = np.arange(bs_kv * seqlen * d).reshape(bs_kv, seqlen, d)
    memory = (np.ascontiguousarray(plain.transpose(1, 0, 2)) if token_major else plain).reshape(-1)
    for batch_id in sorted({0, bs_kv - 1}):
        for seqlen_offset in (0, _V_TILE_SIZE, seqlen - 96):
            row, offset = _v_key_rows((bs_kv, seqlen, d), batch_id, seqlen_offset, token_major)
            for j in (0, 1, 95):
                start = offset + j * row
                assert (memory[start : start + d] == plain[batch_id, seqlen_offset + j]).all()


def _prior_mask_args(is_prior, prior_full, use_swa, dynamic_sel_mask):
    """The KTileInfo, AttnConfig and AttnTileParams fields the prior-mask predicates read."""
    tile = SimpleNamespace(is_prior=is_prior)
    ac = SimpleNamespace(prior_full=prior_full, use_swa=use_swa)
    atp = SimpleNamespace(dynamic_sel_mask=dynamic_sel_mask, static_causal_range_sel=False)
    return tile, ac, atp


@pytest.mark.parametrize(
    "is_prior, prior_full, use_swa, dynamic_sel_mask, needs_mask, on_scalar",
    [
        (True, False, False, False, True, False),  # the prior_used_len mask (range_select, Vector Engine only)
        (True, True, False, False, False, True),  # the whole prior used: no mask, a tensor_scalar_reduce evict
        (True, True, True, False, True, False),  # a sliding window: the prior's mask also applies the window
        (True, True, False, True, False, False),  # another dynamic mask (context parallelism) still applies
        (False, False, False, False, False, True),
        (False, True, False, False, False, True),
    ],
)
def test_prior_full_mask_routing(is_prior, prior_full, use_swa, dynamic_sel_mask, needs_mask, on_scalar):
    """Which prior K tiles keep the prior_used_len mask, and the engine _row_max_on_scalar would pick for their
    row-max evict. That engine choice is inactive: use_scalar_row_max is False, so every row-max evict runs on the
    Vector Engine. on_scalar only checks that the retained placement logic follows the mask branch."""
    tile, ac, atp = _prior_mask_args(is_prior, prior_full, use_swa, dynamic_sel_mask)
    assert _prior_needs_mask(tile, ac) is needs_mask
    assert _row_max_on_scalar(False, False, tile, atp, ac) is on_scalar


def _cp_args(cp_deg, strided=True, striped=False, use_swa=False, kvp_group_size=0, seqlen_k_active=1 << 20):
    """The AttnConfig fields the strided context-parallel mask routing reads."""
    return SimpleNamespace(
        use_cp=True,
        cp_strided_q_slicing=strided,
        cp_striped_input=striped,
        use_swa=use_swa,
        kvp_group_size=kvp_group_size,
        global_cp_deg=cp_deg,
        prior_full=False,
        seqlen_k_active=seqlen_k_active,
    )


def _k_tile(k_start_pos=0, num_valid_k=_K_TILE_SIZE, is_prior=False):
    """The KTileInfo fields the strided context-parallel mask routing reads."""
    return SimpleNamespace(is_prior=is_prior, k_start_pos=k_start_pos, num_valid_k=num_valid_k)


def _causal_dynamic_mask_atp():
    """The AttnTileParams fields of a causal call with a dynamic (context-parallel) mask."""
    return SimpleNamespace(is_causal=True, dynamic_sel_mask=True, static_causal_range_sel=False)


@pytest.mark.parametrize("cp_deg", [2, 4, 8, 16, 32])
def test_strided_cp_tile_fully_visible(cp_deg):
    """A K tile skips the strided context-parallel mask exactly when every key of it is visible to every row of
    the Q group on every rank: row p of group grp on rank r keeps the keys k <= (grp * 128 + p) * cp_deg + r."""
    ac = _cp_args(cp_deg)
    rows, ranks = np.arange(_Q_GROUP_SIZE), np.arange(cp_deg)
    for grp in range(6):
        min_bound = ((grp * _Q_GROUP_SIZE + rows)[:, None] * cp_deg + ranks[None, :]).min()
        for k_start in range(0, (grp + 1) * _Q_GROUP_SIZE * cp_deg + _K_TILE_SIZE, _K_TILE_SIZE):
            for num_valid_k in (_K_TILE_SIZE, 100):
                tile = _k_tile(k_start, num_valid_k)
                last_key = k_start + min(num_valid_k, _K_TILE_SIZE) - 1
                assert _strided_cp_tile_fully_visible(grp, tile, ac) is bool(last_key <= min_bound)


@pytest.mark.parametrize(
    "fields",
    [
        {"strided": False},  # contiguous slicing: cp_offset can be negative (ring attention)
        {"striped": True},  # striped input: cp_offset can be -1
        {"use_swa": True},  # a sliding window also bounds the keys from below
        {"kvp_group_size": 2},  # interleaved KV has its own masking
    ],
)
def test_strided_cp_tile_fully_visible_other_modes_keep_the_mask(fields):
    assert not _strided_cp_tile_fully_visible(5, _k_tile(), _cp_args(8, **fields))


def test_strided_cp_prior_tile_keeps_the_mask():
    assert not _strided_cp_tile_fully_visible(5, _k_tile(is_prior=True), _cp_args(8))


@pytest.mark.parametrize("seqlen_k_active, visible", [(512, False), (1024, False), (1025, True), (10240, True)])
def test_strided_cp_two_k_tiles_keep_the_mask(seqlen_k_active, visible):
    """Calls with two K tiles or fewer keep the mask on every tile, even on a tile every row could see."""
    assert _strided_cp_tile_fully_visible(3, _k_tile(), _cp_args(2, seqlen_k_active=seqlen_k_active)) is visible


def test_strided_cp_visible_tile_evicts_unmasked():
    """The mask branch sends a fully visible strided context-parallel tile to the unmasked evict and keeps the
    range_select for a tile on the group's diagonal band (group 5, 8 ranks: keys up to 5120 are visible)."""
    ac = _cp_args(8)
    atp = _causal_dynamic_mask_atp()
    visible = _k_tile(4096)
    diagonal = _k_tile(5120)
    assert _k_tile_mask_branch(5, visible, True, ac, atp) == (True, False)
    assert _k_tile_mask_branch(5, diagonal, True, ac, atp) == (False, False)
    # The retained Scalar-placement logic follows the mask branch (use_scalar_row_max is False in the kernel).
    assert _row_max_on_scalar(True, False, visible, atp, ac)
    assert not _row_max_on_scalar(False, False, diagonal, atp, ac)
