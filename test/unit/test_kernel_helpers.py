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
import nki.language as nl
import pytest
from nkilib_src.nkilib.core.utils import kernel_helpers
from nkilib_src.nkilib.core.utils.common_types import ActFnType
from nkilib_src.nkilib.core.utils.kernel_helpers import get_lnc_shard, get_nl_act_fn_from_type

from test.utils.negative_test_helpers import call_with_invalid_argument


class TestGetNlActFnFromType:
    @pytest.mark.parametrize(
        "act_fn,expected",
        [
            (ActFnType.SiLU, nl.silu),
            (ActFnType.GELU, nl.gelu),
            (ActFnType.GELU_Tanh_Approx, nl.gelu_apprx_tanh),
            (ActFnType.Swish, nl.gelu_apprx_sigmoid),
        ],
    )
    def test_returns_correct_activation_function(self, act_fn, expected):
        assert get_nl_act_fn_from_type(act_fn) == expected

    def test_raises_on_invalid_type(self):
        with pytest.raises(AssertionError):
            call_with_invalid_argument(get_nl_act_fn_from_type, "invalid")


class TestGetLncShard:
    @pytest.mark.parametrize("total", [0, 1, 127, 128, 129, 600001, 2048 * 5120])
    @pytest.mark.parametrize("n_prgs", [1, 2, 3])
    @pytest.mark.parametrize("alignment", [1, 128])
    def test_shards_are_contiguous_aligned_and_complete(self, monkeypatch, total, n_prgs, alignment):
        shards = []
        for prg_id in range(n_prgs):
            monkeypatch.setattr(kernel_helpers, "get_program_sharding_info", lambda prg_id=prg_id: (1, n_prgs, prg_id))
            shards.append(get_lnc_shard(total, alignment=alignment))

        next_offset = 0
        for shard_size, shard_offset in shards:
            assert shard_offset == next_offset
            assert shard_size >= 0
            if total >= alignment:
                assert shard_size == 0 or shard_size >= alignment  # no fragment-only shard
            next_offset = shard_offset + shard_size
        assert next_offset == total
        assert sum(1 for shard_size, _ in shards if shard_size % alignment) <= 1  # one leftover holder

    def test_matches_round_robin_split_without_alignment(self, monkeypatch):
        for prg_id in range(3):
            monkeypatch.setattr(kernel_helpers, "get_program_sharding_info", lambda prg_id=prg_id: (1, 3, prg_id))
            assert get_lnc_shard(10) == (10 // 3 + (1 if prg_id < 10 % 3 else 0), (10 // 3) * prg_id + min(prg_id, 1))

    @pytest.mark.parametrize(
        "total, alignment, expected",
        [
            (600001, 128, [(300032, 0), (299969, 300032)]),  # last program owns the last group
            (1536, 1024, [(1536, 0), (0, 1536)]),  # one group: program 0 owns it and the leftover
            (512, 1024, [(512, 0), (0, 512)]),  # no full group: program 0 takes the leftover
        ],
    )
    def test_leftover_goes_to_owner_of_last_group(self, monkeypatch, total, alignment, expected):
        for prg_id, expected_shard in enumerate(expected):
            monkeypatch.setattr(kernel_helpers, "get_program_sharding_info", lambda prg_id=prg_id: (1, 2, prg_id))
            assert get_lnc_shard(total, alignment=alignment) == expected_shard
