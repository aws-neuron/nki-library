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

"""Shapes of the grouped_mm device tests and the plans trn2 picks for them, shared with the host planner tests."""

ROUTINGS = ["balanced", "imbalanced", "random", "unassigned", "middle_empty", "one_expert"]

# fmt: off
# (rows, d, d2, num_experts, routing, dtype, lnc, b_transposed). FAST_2D_3D_PLANS names the plan trn2 picks at the
# case's LNC (checked by TestGroupedMmPlan): kernel, block runs, weight-column chunks, unrolled table rows. Rows in
# FULL_ONLY_2D_3D run in the full suite only: other fast rows reach their branches.
FAST_2D_3D = [
    (2048, 512, 1024, 8, "random", "bfloat16", 2, False),
    (2048, 512, 1024, 8, "middle_empty", "bfloat16", 2, True),
    (1024, 2048, 4096, 4, "imbalanced", "bfloat16", 2, False),
    (384, 256, 512, 3, "unassigned", "float32", 2, False),
    (2048, 2880, 5760, 4, "balanced", "bfloat16", 2, False),
    (1024, 128, 32768, 4, "random", "bfloat16", 2, False),
    (512, 128, 256, 1, "one_expert", "bfloat16", 1, False),
    (640, 128, 256, 8, "one_expert", "float16", 1, False),
    # Unassigned rows at LNC=1, where the simulator leaves unwritten output rows NaN.
    (2048, 512, 1024, 8, "unassigned", "bfloat16", 1, False),
    (384, 256, 512, 3, "unassigned", "float32", 1, False),
    (1024, 128, 32768, 4, "unassigned", "bfloat16", 1, False),
    (1000, 128, 12288, 4, "unassigned", "bfloat16", 1, False),
    (100, 128, 512, 4, "unassigned", "bfloat16", 1, False),
    # Unrolled table rows; tiles over the SBUF budget; transposed weights on tile items and with D % 128 != 0.
    (3000, 1536, 1024, 2, "balanced", "bfloat16", 1, False),
    (8192, 512, 1024, 2, "balanced", "bfloat16", 1, False),
    (1024, 2048, 3072, 4, "random", "bfloat16", 1, True),
    (1024, 200, 1024, 4, "random", "bfloat16", 1, True),
    (1024, 4096, 1536, 8, "imbalanced", "bfloat16", 2, True),
    # More than 128 experts: the schedule build's second block of experts.
    (2048, 256, 512, 129, "middle_empty", "bfloat16", 1, False),
    (2048, 256, 512, 129, "middle_empty", "bfloat16", 2, False),
    (2048, 256, 512, 200, "random", "bfloat16", 1, False),
    (2048, 256, 512, 200, "random", "bfloat16", 2, False),
    # One table row per loop iteration (a lone block item per row); a partial last 128-wide slice of D
    # on the per-expert kernel; experts under 128 rows on the column-chunked path.
    (1024, 128, 6144, 4, "random", "bfloat16", 1, False),
    (1024, 200, 20480, 4, "random", "bfloat16", 1, False),
    (2048, 2880, 5760, 8, "random", "bfloat16", 2, False),
]
FAST_2D_3D_PLANS = [
    ("flat", True, False, False),     # split columns
    ("flat", True, False, False),     # transposed weights
    ("flat", False, False, False),    # D over the block limit
    ("flat", False, False, False),    # fp32
    ("flat", False, True, False),     # weights over SBUF
    ("ragged", False, False, False),  # wide output whose weights fit the per-expert kernel
    ("flat", True, False, False),     # one expert
    ("flat", True, False, False),     # every row on one of eight experts
    ("flat", True, False, False),
    ("flat", False, False, False),
    ("ragged", False, False, False),  # wide output whose weights fit the per-expert kernel at LNC=1
    ("ragged", False, False, False),
    ("ragged", False, False, False),  # fewer than 128 rows
    ("flat", False, False, True),
    ("flat", True, False, True),
    ("flat", False, False, True),     # tile items over the budget, the per-expert kernel ruled out
    ("flat", True, False, False),
    ("flat", False, False, False),    # token gradient of a 4096 -> 1536 projection
    ("flat", True, False, False),
    ("flat", True, False, False),
    ("flat", True, False, False),
    ("flat", True, False, False),
    ("flat", True, False, False),     # one block item and two tile items per row, one row per iteration
    ("ragged", False, False, False),  # D % 128 != 0 on the per-expert kernel
    ("flat", False, True, False),     # weights over SBUF, with experts under 128 rows
]
FULL_ONLY_2D_3D = {
    (2048, 512, 1024, 8, "random", "bfloat16", 2, False),
    (2048, 512, 1024, 8, "middle_empty", "bfloat16", 2, True),
    (512, 128, 256, 1, "one_expert", "bfloat16", 1, False),
    (2048, 256, 512, 129, "middle_empty", "bfloat16", 2, False),
    (2048, 256, 512, 200, "random", "bfloat16", 1, False),
    (2048, 256, 512, 200, "random", "bfloat16", 2, False),
    (1000, 128, 12288, 4, "unassigned", "bfloat16", 1, False),
}
KEEP_FAST_2D_3D = {
    (2048, 512, 1024, 8, "unassigned", "bfloat16", 1, False):
        "only fast bf16 flat-kernel row whose unassigned rows the simulator leaves NaN unless the zero fill writes them",
    (2048, 256, 512, 129, "middle_empty", "bfloat16", 1, False):
        "only fast 2Dx3D row with more than 128 experts, which runs the schedule build's second expert block",
    (1024, 128, 6144, 4, "random", "bfloat16", 1, False):
        "only fast trn2 row that runs the flat 2Dx3D block loop one table row per iteration",
    (1024, 200, 20480, 4, "random", "bfloat16", 1, False):
        "only fast per-expert 2Dx3D row whose contraction has a partial last 128-wide slice",
    (2048, 2880, 5760, 8, "random", "bfloat16", 2, False):
        "only fast trn2 row that runs experts under 128 rows on the column-chunked 2Dx3D path",
}
# Fast on trn2 only: one target's copy runs the path the row is for.
TRN2_FAST_2D_3D = {
    (1024, 200, 1024, 4, "random", "bfloat16", 1, True),
    (1024, 128, 6144, 4, "random", "bfloat16", 1, False),
    (2048, 2880, 5760, 8, "random", "bfloat16", 2, False),
}
# Fast on trn3_a0 only: the trn2 copy reaches no branch the other fast rows miss.
TRN3_FAST_2D_3D = {
    (2048, 2880, 5760, 4, "balanced", "bfloat16", 2, False),
}
# Plans without DMA transposes, the default when the compiler lowers DMA transposes to PE transposes: trn3 tile and
# block items that transpose their tokens on the PE, and transposed weights, which no kernel then takes.
FAST_2D_3D_PE = [
    (2048, 512, 1024, 8, "random", "bfloat16", 2, False),
    (1024, 2048, 4096, 4, "imbalanced", "bfloat16", 2, False),
    (2048, 512, 1024, 8, "middle_empty", "bfloat16", 2, True),
]
FULL_2D_3D = [
    (rows, d, d2, e, routing, "bfloat16", 2, False)
    for rows, d, d2, e in [(12288, 2880, 2880, 32), (20480, 128, 1024, 2), (4096, 2880, 5760, 32), (16384, 2048, 4096, 16),
                           (1024, 112, 1232, 11), (513, 128, 256, 8)]
    for routing in ROUTINGS
] + [
    # Token gradient of the (16384, 2048) x (16, 2048, 4096) layer: the weights in their stored (E, K, N) layout.
    (16384, 4096, 2048, 16, routing, "bfloat16", 2, True)
    for routing in ROUTINGS
]
FAST_2D_2D = [
    (2048, 512, 1024, 8, "random", "bfloat16", 2),
    (4096, 2048, 192, 8, "middle_empty", "bfloat16", 2),
    (4096, 2880, 5760, 5, "imbalanced", "bfloat16", 2),
    (512, 128, 256, 4, "unassigned", "bfloat16", 2),
    (1024, 256, 512, 3, "random", "float32", 2),
    (2048, 128, 512, 1, "one_expert", "bfloat16", 1),
    # More than 128 experts: the schedule build's second block (flat), and the per-expert kernel's (fp32).
    (2048, 256, 512, 129, "middle_empty", "bfloat16", 1),
    (2048, 256, 512, 129, "middle_empty", "bfloat16", 2),
    (2048, 256, 512, 200, "random", "bfloat16", 1),
    (2048, 256, 512, 200, "random", "bfloat16", 2),
    (2048, 256, 512, 129, "random", "float32", 1),
    # At least 512 rows per expert on the per-expert kernel: its unmasked loop over whole chunks.
    (2048, 128, 256, 4, "random", "float32", 1),
]
# Fast on trn2 only: the trn3 copy of the row reaches no branch the other trn3 rows miss.
TRN2_FAST_2D_2D = {(2048, 512, 1024, 8, "random", "bfloat16", 2)}
FULL_ONLY_2D_2D = {
    (2048, 256, 512, 129, "middle_empty", "bfloat16", 2),
    (2048, 256, 512, 200, "random", "bfloat16", 1),
    (2048, 256, 512, 200, "random", "bfloat16", 2),
}
KEEP_FAST_2D_2D = {
    (2048, 256, 512, 129, "middle_empty", "bfloat16", 1):
        "only fast flat 2Dx2D row with more than 128 experts, which runs the schedule build's second expert block",
    (2048, 256, 512, 129, "random", "float32", 1):
        "only fast per-expert 2Dx2D row with more than 128 experts, which loads the second block's start offsets",
    (2048, 128, 256, 4, "random", "float32", 1):
        "only fast per-expert 2Dx2D row with 512 rows per expert or more, which runs the unmasked whole-chunk loop",
}
# Kernel, and whether the flat kernel runs in output passes.
FAST_2D_2D_PLANS = [
    ("flat", False),
    ("flat", False),    # d1 > d2
    ("flat", True),
    ("ragged", False),  # t below a flat group
    ("ragged", False),  # fp32
    ("flat", False),    # one expert
    ("flat", False),
    ("flat", False),
    ("flat", False),
    ("flat", False),
    ("ragged", False),  # fp32
    ("ragged", False),  # fp32, T >= 512 x E
]
FULL_2D_2D = [
    (rows, d1, d2, e, routing, "bfloat16", 2)
    for rows, d1, d2, e in [(12288, 2880, 2880, 32), (12288, 5760, 2880, 32), (32768, 128, 2048, 16),
                            (16384, 2048, 4096, 16), (16384, 4096, 2048, 16), (1024, 112, 1232, 11)]
    for routing in ROUTINGS
]
# (kernel, rows, d, d2, num_experts, lnc): calls no kernel takes.
REJECTED = [
    ("2d_3d", 512, 128, 257, 4, 2),     # output columns not divisible by the program count
    ("2d_3d", 64, 128, 256, 1, 1),      # fewer than 128 rows on one expert, which only the flat kernel takes
    ("2d_2d", 64, 128, 256, 4, 1),      # fewer than 128 rows
]
# Rejected by the plan alone: their inputs are too large to build for a device test.
PLAN_ONLY_REJECTED = [
    ("2d_3d", 1024, 16384, 131072, 2, 1),  # an expert's weights reach 2**31 elements
    ("2d_3d", 512, 32769, 256, 2, 1),      # a row of a exceeds one 64 KiB DMA descriptor element
    ("2d_2d", 2048, 32768, 65536, 2, 1),   # an expert's result reaches 2**31 elements
]
# (rows, cols, num_experts, routing, lnc): unassigned tails of whole tiles plus a remainder, of a remainder only, and
# over several zero-tile column chunks.
ZERO_FILL = [
    (2048, 1024, 8, "unassigned", 2),
    (384, 512, 3, "unassigned", 1),
    (1000, 12288, 4, "unassigned", 1),
]
# fmt: on
