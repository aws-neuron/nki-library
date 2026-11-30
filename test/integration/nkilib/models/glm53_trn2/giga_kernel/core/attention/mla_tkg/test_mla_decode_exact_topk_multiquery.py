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

"""
Multi-query verification: exact-top-k MLA decode with THIS step's own positions in the selection.

The core's exact top-k mode keeps a sibling only if it is ``causal AND owned AND selected``. Only a
selection that holds current-step positions separates that from ``causal AND owned``, and speculative
drafts are what put current positions in a top-k row.

Three bugs these arms catch that the existing ones cannot:

* Double counting -- the current rows are in the cache by the time the gather runs, so a selected
  current position is reachable both from its cache row and from the in-band append.
* Keeping unselected causal siblings -- in exact mode a sibling that lost the top-k may not be
  attended. ``mixed`` leaves gaps on purpose.
* Leaking a future sibling -- selected but later than the query, so still masked.

``causal`` is the ordinary step, ``mixed`` the adversarial one, ``None`` the control where every
sibling drops and the softmax must live on priors alone.
"""

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention import (
    mla_decode_attention,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention_torch import (
    mla_decode_attention_torch_ref,
)
from typing_extensions import override

from test.integration.nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.test_mla_decode_utils import (
    build_mla_decode,
    dequant_cache,
)
from test.utils.common_dataclasses import (
    TKG_INFERENCE_ARGS,
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    Platforms,
)
from test.utils.comparators import maxAllClose
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

mla_ref = torch_ref_wrapper(mla_decode_attention_torch_ref)

_KV_LORA = 512
_QK_ROPE = 64
_BLOCK_SIZE = 32
_CP = 8
_KV_SCALE = 1.0


_ABBREVS = {
    "num_seqs": "b",
    "spec": "sq",
    "n_heads": "nh",
    "num_prior": "k",
    "cp_rank": "cpr",
    "global_context": "ctx",
    "current_ids": "cur",
    "resident_fraction": "res",
}

# fmt: off
PARAM_NAMES = "num_seqs, spec, n_heads, num_prior, cp_rank, global_context, current_ids, resident_fraction"
PARAMS = [
    # num_seqs, spec, n_heads, num_prior, cp_rank, global_context, current_ids, resident_fraction
    #
    # 0. res=0.0 gives the rank NO resident prior, so every prior slot is masked and a token's context
    #    is a function of its SIBLING KEEP AND NOTHING ELSE. Deleting the ``selected_current`` multiply
    #    was measured to fail this arm, the other two ``mixed`` arms and the control, while leaving both
    #    ``causal`` arms green -- which is the right answer, since with every causal sibling selected the
    #    gate is provably a no-op. This arm is the one that localizes such a failure to the keep rather
    #    than to anything gathered.
    (1, 8, 8, 512, 0, 8192, "mixed", 0.0),
    # 1-2. THE SHIPPING LNC1 PER-RANK SHAPE. 128 ranks factor as 16 token groups x 8 CP ranks with one
    #      sequence per group, so a rank verifies ONE sequence's 8 spec slots across all 64 heads, over
    #      the production 2048-wide selection. This is the shape the MTP draft loop will run, and the
    #      shape at which the current-sibling path has never executed.
    (1, 8, 64, 2048, 0, 128 * 1024, "causal", None),
    (1, 8, 64, 2048, 0, 128 * 1024, "mixed", None),
    # 3. seq_count > 1. build_prior_index resolves sequences in groups bounded by the block-table
    #    budget, and at the shipping shape (512 blocks/sequence, one sequence) the group is always ONE
    #    -- so the multi-sequence copy-back of rows, key positions AND the current-sibling table is
    #    dead code there. A short context shrinks max_blocks to 32, which puts all 4 sequences in one
    #    pass and makes a sibling table written at the wrong sequence offset visible. res=0.0 again, so
    #    a table landing at the wrong sequence offset cannot hide behind resident priors.
    (4, 8, 8, 512, 3, 8192, "mixed", 0.0),
    # 4. CONTROL: exact mode, nothing current selected. Every sibling drops, including each token's
    #    OWN row, and the answer must come from resident priors alone with a finite lse. This is the
    #    arm that proves selection is what gates the append -- if the kernel kept its own row
    #    regardless, this one fails. It needs priors, so res stays None.
    (1, 8, 8, 512, 0, 8192, None, None),
    # 5. spec == 1 under exact semantics: the token selects its own position and nothing else, so the
    #    degenerate single-query path still has to route one sibling through the selected test.
    (1, 1, 8, 512, 0, 8192, "causal", 0.0),
]
# fmt: on

MLA_EXACT_PARAMS = [pytest.param(*case, marks=pytest.mark.fast) for case in PARAMS]

# fmt: off
WINDOW_PARAM_NAMES = f"{PARAM_NAMES}, tok_start, tok_count, write_kv_cache"
WINDOW_PARAMS = [
    # The LNC2 split of the shipping shape: each program scores two of the four token pairs, and
    # only program 0 writes the cache. Windows inside one sequence ramp the sibling iota and the
    # prior-index tables from mid-sequence.
    (*PARAMS[2], 0, 4, True),
    (*PARAMS[2], 4, 4, False),
    # Several sequences: a window of whole sequences, and one inside the second sequence, both away
    # from sequence 0 so a table resolved at the wrong sequence offset is visible.
    (*PARAMS[3], 8, 16, False),
    (*PARAMS[3], 10, 4, True),
]
# fmt: on
_ABBREVS.update({"tok_start": "ts", "tok_count": "tc", "write_kv_cache": "wkv"})


def _assert_arm_is_not_vacuous(inputs: dict, num_seqs: int, spec: int, mode: str) -> None:
    """
    Fail the arm if the selection does not actually contain what the arm claims to test.

    Without this the whole file can pass for the wrong reason: a builder that quietly planted nothing
    leaves the kernel on its old code path, the reference agrees, and the result looks like evidence.
    """
    gather = np.asarray(inputs["gather_indices"])  # [num_seqs, spec, num_prior]
    base = int(np.asarray(inputs["positions"])[0])
    siblings = set(range(base, base + spec))

    planted = [[sorted(siblings & set(gather[s, j].tolist())) for j in range(spec)] for s in range(num_seqs)]
    total = sum(len(row) for seq in planted for row in seq)

    if mode is None:
        assert total == 0, f"control arm must select no current position, found {total}"
        return

    assert total > 0, "no current position reached the selection; the arm would not exercise exact mode"
    for s in range(num_seqs):
        for j in range(spec):
            own = base + j
            if mode == "causal":
                assert planted[s][j] == sorted(range(base, own + 1)), f"seq {s} slot {j}: {planted[s][j]}"
            else:
                assert own in planted[s][j], f"seq {s} slot {j} must select its own position"
    if mode == "mixed" and spec > 2:
        future = any(p > base + j for s in range(num_seqs) for j in range(spec) for p in planted[s][j])
        # A gap is a CAUSAL sibling the selector passed over -- the only thing that separates
        # ``selected`` from ``causal``. Slots 0 and 1 cannot have one, hence j > 1.
        gaps = any(
            base + e not in planted[s][j] for s in range(num_seqs) for j in range(spec) if j > 1 for e in range(j)
        )
        assert future, "mixed arm must select at least one FUTURE sibling for the causal mask to drop"
        assert gaps, "mixed arm must leave at least one causal sibling UNSELECTED"


@pytest_test_metadata(name="GLM53 MLA Decode Attention - exact top-k multi-query verification")
@pytest_marks(["attention", "mla", "tkg", "glm53"])
@pytest.mark.platforms(exclude=[platform for platform in Platforms if platform != Platforms.TRN2])
class TestGlm53MlaDecodeExactTopkMultiQuery:
    @pytest_parametrize(PARAM_NAMES, MLA_EXACT_PARAMS, abbrevs=_ABBREVS)
    def test_mla_decode_exact_topk(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_seqs: int,
        spec: int,
        n_heads: int,
        num_prior: int,
        cp_rank: int,
        global_context: int,
        current_ids: str,
        resident_fraction: float,
    ):
        """Verify all `spec` query slots at once with current positions inside the top-k selection."""
        _run_exact_topk(
            test_manager,
            platform_target,
            num_seqs,
            spec,
            n_heads,
            num_prior,
            cp_rank,
            global_context,
            current_ids,
            resident_fraction,
        )

    @pytest_parametrize(WINDOW_PARAM_NAMES, [pytest.param(*case) for case in WINDOW_PARAMS], abbrevs=_ABBREVS)
    def test_mla_decode_exact_topk_token_window(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_seqs: int,
        spec: int,
        n_heads: int,
        num_prior: int,
        cp_rank: int,
        global_context: int,
        current_ids: str,
        resident_fraction: float,
        tok_start: int,
        tok_count: int,
        write_kv_cache: bool,
    ):
        """Score a token window of the step: its rows must equal the whole step's, and only they are written."""
        _run_exact_topk(
            test_manager,
            platform_target,
            num_seqs,
            spec,
            n_heads,
            num_prior,
            cp_rank,
            global_context,
            current_ids,
            resident_fraction,
            tok_start,
            tok_count,
            write_kv_cache,
        )


def _run_exact_topk(
    test_manager: Orchestrator,
    platform_target: Platforms,
    num_seqs: int,
    spec: int,
    n_heads: int,
    num_prior: int,
    cp_rank: int,
    global_context: int,
    current_ids: str,
    resident_fraction: float,
    tok_start: int = 0,
    tok_count: int = -1,
    write_kv_cache: bool = True,
) -> None:
    """Run one exact-top-k arm, optionally over a token window of the step."""
    tokens = num_seqs * spec

    def _inputs():
        inputs = build_mla_decode(
            num_seqs=num_seqs,
            spec=spec,
            num_heads=n_heads,
            kv_lora_rank=_KV_LORA,
            qk_rope_dim=_QK_ROPE,
            num_prior=num_prior,
            block_size=_BLOCK_SIZE,
            local_rows_per_seq=global_context // _CP,
            global_context=global_context,
            cp_degree=_CP,
            cp_rank=cp_rank,
            dtype="bfloat16",
            resident_fraction=resident_fraction,
            current_in_selection=current_ids,
        )
        _assert_arm_is_not_vacuous(inputs, num_seqs, spec, current_ids)
        inputs["tok_start"] = tok_start
        inputs["tok_count"] = tok_count
        inputs["write_kv_cache"] = write_kv_cache
        return inputs

    def output_tensor_descriptor(ki):
        cache = ki["kv_cache.must_alias_input"]
        return {
            "ctx": np.zeros((tokens, n_heads, _KV_LORA), dtype=ki["q_absorbed"].dtype),
            "lse": np.zeros((tokens, n_heads), dtype=np.float32),
            "kv_cache": np.zeros(cache.shape, dtype=cache.dtype),
        }

    def _comparator(golden_dict, output_tensors):
        """
        Compare the packed cache logically, and ctx/lse at the default tolerance.

        ``ctx`` and ``lse`` MUST be listed: ``CustomComparatorProducer.produce`` returns this dict
        AS the whole golden, so an omitted name is never compared. Without them this is a KV-cache
        test, and the cache write does not depend on the sibling keep -- which is how the first
        version of this file passed a mutation that deleted the gate outright.
        """
        cache_golden = golden_dict["kv_cache"]
        # A window writes only its own rows; the rest of each output is whatever the buffer held. The
        # validator receives the raw output bytes.
        rows = slice(tok_start, tokens if tok_count < 0 else tok_start + tok_count)

        class _CacheValidator(CustomValidator):
            @override
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                return maxAllClose(
                    dequant_cache(inference_output, _KV_SCALE, _QK_ROPE, _KV_LORA),
                    dequant_cache(cache_golden, _KV_SCALE, _QK_ROPE, _KV_LORA),
                    rtol=3e-2,
                    atol=1e-2,
                    verbose=1,
                )

        def _window_validator(name: str) -> CustomValidatorWithOutputTensorData:
            golden = golden_dict[name]
            out_dtype = output_tensors[name].dtype

            class _WindowValidator(CustomValidator):
                @override
                def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                    return maxAllClose(
                        inference_output.view(out_dtype).reshape(golden.shape)[rows].astype(np.float32),
                        golden[rows].astype(np.float32),
                        rtol=3e-2,
                        atol=1e-2,
                        verbose=1,
                    )

            return CustomValidatorWithOutputTensorData(validator=_WindowValidator, output_ndarray=output_tensors[name])

        return {
            "ctx": _window_validator("ctx"),
            "lse": _window_validator("lse"),
            "kv_cache": CustomValidatorWithOutputTensorData(
                validator=_CacheValidator, output_ndarray=output_tensors["kv_cache"]
            ),
        }

    inference_args = TKG_INFERENCE_ARGS
    if n_heads > 8 or tok_count >= 0:
        # A profiled 64-head run overflows the notification queue (NRT_EXEC_SW_NQ_OVERFLOW, 1204);
        # the runtime only defaults this when it is absent from env_vars, so a shell export misses.
        # A window leaves the rest of ctx/lse unwritten, which the determinism check would compare.
        inference_args = InferenceArgs(
            enable_determinism_check=tok_count < 0,
            num_runs=10,
            env_vars={"NEURON_RT_ENABLE_DGE_NOTIFICATIONS": "0"},
        )

    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=mla_decode_attention,
        torch_ref=mla_ref,
        kernel_input_generator=lambda _config: _inputs(),
        output_tensor_descriptor=output_tensor_descriptor,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=1, platform_target=platform_target),
        rtol=3e-2,
        atol=1e-2,
        inference_args=inference_args,
        custom_comparator=_comparator,
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-x"])
