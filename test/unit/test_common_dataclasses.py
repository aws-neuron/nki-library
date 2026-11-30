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
import json
import logging
import subprocess
from unittest.mock import patch

import pytest

from test.utils.common_dataclasses import (
    PYTEST_XDIST_WORKER_ENV,
    TKG_INFERENCE_ARGS,
    CompilerArgs,
    InferenceArgs,
    InstanceSize,
    KernelArgs,
    LazyGoldenGenerator,
    ModelTestType,
    NeuronDeviceInfo,
    NeuronLsReport,
    Platforms,
    ResolvedHost,
    StrippedNeuronLsOutput,
    ValidationArgs,
    _iter_model_configs,
    default_collective_address,
    is_model_test_type,
    is_xdist_worker,
    looks_like_json,
    neuron_ls_json_command,
    prepare_model_parametrize,
    resolve_probe_worker_count,
    strip_neuron_ls_warnings,
    unpack_model_config,
)


class TestInferenceArgs:
    @pytest.mark.parametrize(
        "kwargs,enabled,num_runs",
        [
            ({}, True, 3),
            ({"enable_determinism_check": True}, True, 3),
            ({"enable_determinism_check": False}, False, 1),
            ({"num_runs": 5}, True, 5),
            ({"enable_determinism_check": False, "num_runs": 5}, False, 5),
            ({"collective_ranks": 2}, True, 3),
            ({"profile_all_runs": True}, True, 3),
        ],
    )
    def test_defaults_and_overrides(self, kwargs, enabled, num_runs):
        args = InferenceArgs(**kwargs)
        assert args.enable_determinism_check is enabled
        assert args.num_runs == args.resolved_num_runs == num_runs

    def test_kernel_args_default(self):
        args = KernelArgs(kernel_func=lambda: None, compiler_input=CompilerArgs(platform_target=Platforms.TRN2))
        assert args.inference_args.enable_determinism_check is True
        assert args.inference_args.resolved_num_runs == 3

    def test_tkg_override_preserved(self):
        assert TKG_INFERENCE_ARGS.enable_determinism_check is True
        assert TKG_INFERENCE_ARGS.resolved_num_runs == 10


class TestPlatformsIsTrn3:
    @pytest.mark.parametrize(
        "platform,expected",
        [
            (Platforms.TRN1, False),
            (Platforms.TRN2, False),
            (Platforms.TRN3, True),
            (Platforms.TRN3_A0, True),
        ],
    )
    def test_is_trn3(self, platform, expected):
        assert platform.is_trn3() == expected


class TestPlatformsGetCompileTarget:
    @pytest.mark.parametrize(
        "platform,expected",
        [
            (Platforms.TRN1, "trn1"),
            (Platforms.TRN2, "trn2"),
            (Platforms.TRN3, "trn3"),
            (Platforms.TRN3_A0, "trn3pre"),
            (Platforms.TRN3_PDS, "trn3"),
            (Platforms.TRN3_PDS_A0, "trn3pre"),
        ],
    )
    def test_get_compile_target(self, platform, expected):
        assert platform.get_compile_target() == expected


class TestPlatformsDefaultLogicalNcConfig:
    @pytest.mark.parametrize(
        "platform,expected",
        [
            (Platforms.TRN1, 1),
            (Platforms.TRN2, 2),
            (Platforms.TRN3, 2),
            (Platforms.TRN3_A0, 2),
            (Platforms.TRN3_PDS, 2),
            (Platforms.TRN3_PDS_A0, 2),
        ],
    )
    def test_default_logical_nc_config(self, platform, expected):
        assert platform.default_logical_nc_config() == expected

    @pytest.mark.parametrize("platform", list(Platforms), ids=str)
    def test_compiler_args_without_a_logical_nc_config_take_the_platform_default(self, platform):
        assert CompilerArgs(platform_target=platform).logical_nc_config == platform.default_logical_nc_config()

    def test_a_given_logical_nc_config_wins_over_the_platform_default(self):
        assert CompilerArgs(platform_target=Platforms.TRN2, logical_nc_config=1).logical_nc_config == 1


class TestPlatformsFromStrSafe:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("trn2", Platforms.TRN2),
            ("trn3_pds_a0", Platforms.TRN3_PDS_A0),
        ],
    )
    def test_known_value_parses(self, value, expected):
        assert Platforms.from_str_safe(value) == expected

    @pytest.mark.parametrize("value", ["bogus", "TRN2", "", "trn2.48xlarge"])
    def test_unknown_value_returns_none(self, value):
        # Unrecognized strings degrade to None rather than raising.
        assert Platforms.from_str_safe(value) is None


class TestModelTestType:
    def test_test_id_prefix(self):
        assert ModelTestType.BROAD.test_id_prefix == "BROAD"
        assert ModelTestType.GENERALITY.test_id_prefix == "GENERALITY"
        assert ModelTestType.OPTIMAL.test_id_prefix == "OPTIMAL"


class TestIsModelTestType:
    @pytest.mark.parametrize(
        "test_type,expected",
        [
            ("BROAD", True),
            ("BROAD_some_test", True),
            ("GENERALITY_test", True),
            ("OPTIMAL_config", True),
            ("TIER0_ln-2", True),
            ("manual", False),
            ("random", False),
        ],
    )
    def test_is_model_test_type(self, test_type, expected):
        assert is_model_test_type(test_type) == expected


class TestIterModelConfigs:
    def test_dict_format(self):
        configs = {
            ModelTestType.BROAD: [[1, 2], [3, 4]],
            ModelTestType.OPTIMAL: [[5, 6]],
        }
        result = list(_iter_model_configs(configs))
        assert result == [
            (ModelTestType.BROAD, [1, 2], None),
            (ModelTestType.BROAD, [3, 4], None),
            (ModelTestType.OPTIMAL, [5, 6], None),
        ]

    def test_flat_list_format(self):
        configs = [[1, 2], [3, 4]]
        result = list(_iter_model_configs(configs))
        assert result == [
            (ModelTestType.BROAD, [1, 2], None),
            (ModelTestType.BROAD, [3, 4], None),
        ]

    def test_platform_restricted_entry(self):
        platforms = {Platforms.TRN3, Platforms.TRN3_A0}
        configs = {
            ModelTestType.TIER0: [
                ([1, 2], platforms),
                [3, 4],
            ],
        }
        result = list(_iter_model_configs(configs))
        assert result == [
            (ModelTestType.TIER0, [1, 2], platforms),
            (ModelTestType.TIER0, [3, 4], None),
        ]


class TestPrepareModelParametrize:
    def test_dict_format(self):
        configs = {
            ModelTestType.BROAD: [[1, 2]],
            ModelTestType.GENERALITY: [[3, 4]],
        }
        params, ids = prepare_model_parametrize(configs)
        assert params == [[1, 2], [3, 4]]
        assert ids == ["BROAD_1-2", "GENERALITY_3-4"]

    def test_flat_list_format(self):
        configs = [[1, 2], [3, 4]]
        params, ids = prepare_model_parametrize(configs)
        assert params == [[1, 2], [3, 4]]
        assert ids == ["BROAD_1-2", "BROAD_3-4"]

    def test_custom_id_formatter(self):
        configs = {ModelTestType.OPTIMAL: [[10, 20]]}
        params, ids = prepare_model_parametrize(configs, id_formatter=lambda p: f"x{p[0]}")
        assert ids == ["OPTIMAL_x10"]

    def test_empty_dict(self):
        params, ids = prepare_model_parametrize({})
        assert params == []
        assert ids == []


class TestUnpackModelConfig:
    def test_tuple_entry(self):
        mt, params = unpack_model_config((ModelTestType.GENERALITY, [1, 2, 3]))
        assert mt == ModelTestType.GENERALITY
        assert params == [1, 2, 3]

    def test_raw_list_defaults_to_broad(self):
        mt, params = unpack_model_config([1, 2, 3])
        assert mt == ModelTestType.BROAD
        assert params == [1, 2, 3]


class TestValidationArgsEqualNanInf:
    def test_default_equal_nan_inf_is_false(self):
        golden = LazyGoldenGenerator(lazy_golden_generator=lambda: {}, output_ndarray={})
        args = ValidationArgs(golden_output=golden)
        assert args.equal_nan_inf is False

    def test_equal_nan_inf_can_be_set_true(self):
        golden = LazyGoldenGenerator(lazy_golden_generator=lambda: {}, output_ndarray={})
        args = ValidationArgs(golden_output=golden, equal_nan_inf=True)
        assert args.equal_nan_inf is True


class TestInferenceArgsHoldBudget:
    """The optional hold budget leaves the existing argument validation as it was. Its default and its declared value
    reaching resolution unclamped are pinned where the budget is resolved, in test_orchestrator_inference_request.py
    and test_orchestrator_scope_checks.py."""

    def test_collective_ranks_validation_is_unchanged(self):
        with pytest.raises(ValueError, match="Unsupported collective_ranks=3"):
            InferenceArgs(collective_ranks=3, hold_budget_seconds=120)

        args = InferenceArgs(collective_ranks=256, hold_budget_seconds=120)
        assert (args.collective_ranks, args.hold_budget_seconds) == (256, 120)


class TestResolvedHostCollectiveAddress:
    def test_address_is_unknown_unless_given_and_positional_fields_keep_their_meaning(self):
        # Existing callers build the record positionally; the address comes last so they keep
        # filling the same fields and get no address.
        host = ResolvedHost("h1", Platforms.TRN2, 64, "dep-1", 2, 4)
        assert (host.num_physical_cores, host.logical_host_id, host.logical_host_rank) == (64, "dep-1", 2)
        assert (host.logical_host_size, host.collective_address) == (4, None)
        assert ResolvedHost("h1", Platforms.TRN2, collective_address="10.0.0.5").collective_address == "10.0.0.5"


class TestDefaultCollectiveAddress:
    """A host reached directly at its SSH destination is addressable by peers at that destination
    only when it is an IP literal; a name may be a controller-local alias."""

    @pytest.mark.parametrize("ssh_host", ["10.0.0.5", "2001:db8::5"])
    def test_an_ip_literal_is_its_own_address(self, ssh_host):
        assert default_collective_address(ssh_host) == ssh_host

    @pytest.mark.parametrize("ssh_host", ["trn2-host-alias", "host.example.com", "10.0.0.5:22", ""])
    def test_anything_else_has_no_address(self, ssh_host):
        assert default_collective_address(ssh_host) is None


class TestResolveProbeWorkerCount:
    """Sizing for the host-probe thread pool, shared by the static capacity probe and the
    fleet reachability probe: bound by the run's parallelism, floored at 1, never exceeding
    the host count."""

    def test_bounded_by_parallelism_cap(self):
        # More hosts than the --maxprocesses cap: the cap wins so probing never outruns the run.
        assert resolve_probe_worker_count(10, 4) == 4

    def test_bounded_by_host_count(self):
        # Fewer hosts than the cap: no point spawning idle workers.
        assert resolve_probe_worker_count(3, 64) == 3

    @pytest.mark.parametrize("cap", [None, 0, -5])
    def test_non_positive_cap_falls_back_to_cpu_count(self, cap):
        # An unset/invalid cap falls back to CPU count (then still clamped to host count).
        with patch("test.utils.common_dataclasses.os.cpu_count", return_value=8):
            assert resolve_probe_worker_count(20, cap) == 8

    def test_never_below_one(self):
        # Defensive: callers short-circuit an empty host list, but the pool size stays >= 1.
        assert resolve_probe_worker_count(0, 8) == 1


class TestIsXdistWorker:
    def test_true_when_worker_env_set(self, monkeypatch):
        # xdist sets the var (to the worker id) in each worker process.
        monkeypatch.setenv(PYTEST_XDIST_WORKER_ENV, "gw0")
        assert is_xdist_worker() is True

    def test_false_when_worker_env_unset(self, monkeypatch):
        # The controller/master process (and a non-xdist run) has no such var.
        monkeypatch.delenv(PYTEST_XDIST_WORKER_ENV, raising=False)
        assert is_xdist_worker() is False

    def test_true_even_for_empty_worker_id(self, monkeypatch):
        # Presence is what marks a worker, not a truthy value — key by membership so an
        # (unusual) empty id still reads as a worker rather than silently as the controller.
        monkeypatch.setenv(PYTEST_XDIST_WORKER_ENV, "")
        assert is_xdist_worker() is True


class TestInstanceSize:
    """InstanceSize parses catalog size strings and owns each size's nominal physical-core count
    (used to core-weight the shared-fleet capacity gate)."""

    @pytest.mark.parametrize(
        "value,expected",
        [
            ("48xlarge", InstanceSize.X_48XLARGE),
            ("3xlarge", InstanceSize.X_3XLARGE),
        ],
    )
    def test_from_str_parses_known_sizes(self, value, expected):
        assert InstanceSize.from_str(value) == expected

    @pytest.mark.parametrize("value", ["99xlarge", "48XLARGE", "", None])
    def test_from_str_maps_unrecognized_to_unknown(self, value):
        # An unrecognized/absent size degrades to UNKNOWN (with a warning) rather than raising,
        # so a new size is flagged rather than silently mis-weighted.
        assert InstanceSize.from_str(value) is InstanceSize.UNKNOWN

    @pytest.mark.parametrize(
        "size,cores",
        [
            (InstanceSize.X_48XLARGE, 128),
            (InstanceSize.X_3XLARGE, 8),
            (InstanceSize.UNKNOWN, 1),  # a host's existence implies at least one core
        ],
    )
    def test_get_core_count(self, size, cores):
        assert size.get_core_count() == cores


def _device(
    neuron_device: int = 0,
    neuroncore_ids: list[int] | None = None,
    lnc: int = 2,
    instance_type: str | None = None,
) -> dict:
    """One neuron-ls device entry (from_dict requires every key below). ``instance_type`` is
    omitted by default, as ``--output-format json`` does; legacy ``--json-output`` sets it."""
    device = {
        "neuron_device": neuron_device,
        "bdf": "0000:aa:00.0",
        "cpu_affinity": "48-95",
        "numa_node": "1",
        "connected_to": [1, 2],
        "nc_count": 4,
        "logical_neuroncore_config": lnc,
        "memory_size": 154618822656,
        "neuroncore_ids": [0, 1, 2, 3] if neuroncore_ids is None else neuroncore_ids,
        "neuron_processes": [],
    }
    if instance_type is not None:
        device["instance_type"] = instance_type
    return device


_ULTRASERVER_INFO = {
    "ultraserver_id": "4569742665279272783",
    "ultraserver_mode": "unset",
    "ultraserver_type": "Switch",
    "ultraserver_size": 4,
    "ultraserver_instance_index": 2,
    "ultraserver_supported_modes": "1: 4-node, 3: 2-node-vertical, 4: single-node",
}


# The warning a newer neuron-ls prints (the Go runtime's, about the CPU), past its prefix, as captured.
_WARNING_TEXT = (
    "sonic/ast only supports (go1.17~1.26 and amd64 CPU) or (go1.20~1.26 and arm64 CPU), but your environment is ..."
)


class TestNeuronLsJsonCommand:
    """The remote/local neuron-ls invocation must survive a fleet where only some hosts have a
    neuron-ls new enough to support instance-level output.

    These tests execute the generated command against stub binaries rather than asserting on its
    text, because the failure that matters is behavioural: an old neuron-ls reports an unknown flag
    on STDOUT, so a command that streams the first attempt prepends that complaint to the
    fallback's JSON and the parse fails.
    """

    @staticmethod
    def _stub(tmp_path, body: str):
        """Write an executable stub neuron-ls that logs each invocation's arguments."""
        log = tmp_path / "calls.log"
        stub = tmp_path / "neuron-ls"
        stub.write_text(f'#!/bin/sh\necho "$@" >> {log}\n{body}\n')
        stub.chmod(0o755)
        return stub, log

    @staticmethod
    def _run(cmd: str) -> str:
        result = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True, timeout=30)
        return result.stdout

    def test_legacy_neuron_ls_yields_only_the_fallback_json(self, tmp_path):
        # Reproduces the real old binary: "unknown flag" on STDOUT with a non-zero exit.
        legacy_json = json.dumps([_device(neuroncore_ids=[0, 1], lnc=1)])
        stub, log = self._stub(
            tmp_path,
            'case "$*" in\n'
            "  *--output-format*) echo \"unknown flag \\`output-format'\"; exit 1 ;;\n"
            f"  *--json-output*) echo '{legacy_json}' ;;\n"
            "esac",
        )
        stdout = self._run(neuron_ls_json_command(str(stub)))

        # The complaint must not reach the parser, and the payload must be the legacy device list.
        assert "unknown flag" not in stdout
        assert NeuronLsReport.from_stdout(stdout).total_physical_cores == 2
        assert "--output-format json" in log.read_text()  # the new flag was still attempted first

    def test_modern_neuron_ls_skips_the_legacy_flag(self, tmp_path):
        new_json = json.dumps({"devices": [_device(neuroncore_ids=[0], lnc=1)]})
        stub, log = self._stub(
            tmp_path,
            'case "$*" in\n'
            f"  *--output-format*) echo '{new_json}' ;;\n"
            '  *--json-output*) echo "legacy should not run" ;;\n'
            "esac",
        )
        stdout = self._run(neuron_ls_json_command(str(stub)))

        assert NeuronLsReport.from_stdout(stdout).total_physical_cores == 1
        assert "--json-output" not in log.read_text()  # one round trip, no wasted invocation

    def test_falls_back_when_the_unknown_flag_exits_zero(self, tmp_path):
        # A zero exit is not enough: the payload's shape decides, so a usage message also falls back.
        legacy_json = json.dumps([_device(neuroncore_ids=[0, 1, 2, 3], lnc=1)])
        stub, _ = self._stub(
            tmp_path,
            'case "$*" in\n'
            '  *--output-format*) echo "usage: neuron-ls [options]"; exit 0 ;;\n'
            f"  *--json-output*) echo '{legacy_json}' ;;\n"
            "esac",
        )
        stdout = self._run(neuron_ls_json_command(str(stub)))

        assert "usage:" not in stdout
        assert NeuronLsReport.from_stdout(stdout).total_physical_cores == 4

    @pytest.mark.parametrize("first_answer", ["%s\\n", "WARNING: x\\r\\n%s\\r\\n"])
    def test_json_shaped_answer_with_a_nonzero_exit_falls_back(self, tmp_path, first_answer):
        # The first attempt is taken only when it exits 0 and opens JSON, as the provisioning
        # readiness gate's reader takes it; JSON on a failed exit is not trusted.
        new_json = json.dumps({"devices": [_device(neuroncore_ids=[0], lnc=1)]})
        legacy_json = json.dumps([_device(neuroncore_ids=[0, 1, 2], lnc=1)])
        stub, log = self._stub(
            tmp_path,
            'case "$*" in\n'
            f"  *--output-format*) printf '{first_answer}' '{new_json}'; exit 1 ;;\n"
            f"  *--json-output*) echo '{legacy_json}' ;;\n"
            "esac",
        )
        stdout = self._run(neuron_ls_json_command(str(stub)))

        assert "--json-output" in log.read_text()
        assert NeuronLsReport.from_stdout(stdout).total_physical_cores == 3

    def test_forces_lnc_for_both_attempts(self):
        # LNC is forced so the probe counts physical cores the way the worker will see them;
        # the fallback is a separate process and needs the same environment.
        env = f"NEURON_LOGICAL_NC_CONFIG={NeuronDeviceInfo.logical_neuroncore_config}"
        assert neuron_ls_json_command("/bin/neuron-ls").count(env) == 2

    @staticmethod
    def _run_merged(cmd: str) -> str:
        """Run ``cmd`` as a remote exec that merges stderr into stdout would."""
        result = subprocess.run(["/bin/sh", "-c", f"{{ {cmd}; }} 2>&1"], capture_output=True, text=True, timeout=30)
        return result.stdout

    def test_new_flag_answer_behind_warning_lines_is_taken_without_the_fallback(self, tmp_path):
        # A newer neuron-ls can put warning lines, with CRLF ends, ahead of its JSON on stdout. The
        # answer is still the new format's, so the legacy flag (which lacks instance info) must not run.
        new_json = json.dumps({"devices": [_device(neuroncore_ids=[0, 1, 2, 3], lnc=2)]})
        stub, log = self._stub(
            tmp_path,
            'case "$*" in\n'
            f"  *--output-format*) printf '\\r\\nWARNING: {_WARNING_TEXT}\\r\\n  WARNING: second\\r\\n%s\\r\\n' '{new_json}' ;;\n"
            '  *--json-output*) echo "legacy should not run" ;;\n'
            "esac",
        )
        stdout = self._run(neuron_ls_json_command(str(stub)))

        assert "--json-output" not in log.read_text()
        assert NeuronLsReport.from_stdout(stdout).total_physical_cores == 8

    def test_fallback_discards_a_warning_on_stderr(self, tmp_path):
        # The fallback's stderr is discarded too, so an exec that merges the streams cannot put
        # the warning, or anything else neuron-ls writes there, ahead of the legacy JSON.
        legacy_json = json.dumps([_device(neuroncore_ids=[0, 1], lnc=1)])
        stub, _ = self._stub(
            tmp_path,
            'case "$*" in\n'
            "  *--output-format*) echo \"unknown flag \\`output-format'\"; exit 1 ;;\n"
            f"  *--json-output*) echo 'WARNING: {_WARNING_TEXT}' >&2; echo 'not json' >&2; echo '{legacy_json}' ;;\n"
            "esac",
        )
        stdout = self._run_merged(neuron_ls_json_command(str(stub)))

        assert "WARNING" not in stdout and "not json" not in stdout
        assert NeuronLsReport.from_stdout(stdout).total_physical_cores == 2

    @pytest.mark.parametrize(
        "first_answer",
        [
            "note: something\\n%s\\n",  # other text before the JSON
            "note: something\\nWARNING: x\\n%s\\n",  # other text, then a warning line
            "WARNING: x\\nnote: something\\n%s\\n",  # a warning line, then other text
            "WARNING: x\\n",  # warning lines and nothing else
            "note: WARNING: x\\n%s\\n",  # a line that only contains the prefix
        ],
    )
    def test_other_text_before_the_json_still_falls_back(self, tmp_path, first_answer):
        # Only leading warning lines are skipped; any other text makes the first attempt a miss.
        new_json = json.dumps({"devices": [_device(neuroncore_ids=[0], lnc=1)]})
        legacy_json = json.dumps([_device(neuroncore_ids=[0, 1, 2], lnc=1)])
        stub, log = self._stub(
            tmp_path,
            'case "$*" in\n'
            f"  *--output-format*) printf '{first_answer}' '{new_json}' ;;\n"
            f"  *--json-output*) echo '{legacy_json}' ;;\n"
            "esac",
        )
        stdout = self._run(neuron_ls_json_command(str(stub)))

        assert "--json-output" in log.read_text()
        assert NeuronLsReport.from_stdout(stdout).total_physical_cores == 3

    @pytest.mark.parametrize("indent_first_line", ["", "  "])
    def test_indented_multiline_answer_behind_warnings_is_taken(self, tmp_path, indent_first_line):
        # neuron-ls prints its JSON indented over many lines; only its first line decides the shape.
        payload = json.dumps({"devices": [_device(neuroncore_ids=[0, 1, 2, 3], lnc=2)]}, indent=4)
        answer = tmp_path / "answer.txt"
        answer.write_text(
            f"WARNING: {_WARNING_TEXT}\r\n\r\n" + indent_first_line + payload.replace("\n", "\r\n") + "\r\n"
        )
        stub, log = self._stub(
            tmp_path,
            f'case "$*" in\n  *--output-format*) cat {answer} ;;\n  *--json-output*) echo "legacy should not run" ;;\nesac',
        )
        stdout = self._run(neuron_ls_json_command(str(stub)))

        assert "--json-output" not in log.read_text()
        assert NeuronLsReport.from_stdout(stdout).total_physical_cores == 8

    def test_failed_fallback_keeps_its_stderr_and_exit_status(self, tmp_path):
        # The probe's failure reason is neuron-ls's stderr; discarding it would leave the reason empty.
        stub, _ = self._stub(
            tmp_path,
            "echo 'ERROR: failed to open /dev/neuron0: no such device' >&2; exit 3",
        )
        result = subprocess.run(
            ["/bin/sh", "-c", neuron_ls_json_command(str(stub))], capture_output=True, text=True, timeout=30
        )

        assert result.returncode == 3
        assert result.stdout == ""
        assert result.stderr == "ERROR: failed to open /dev/neuron0: no such device\n"

    def test_host_without_awk_falls_back_cleanly(self, tmp_path):
        # awk is the command's only dependency besides neuron-ls; without it the shape check misses,
        # and its complaint must not reach a merged stdout ahead of the fallback's JSON.
        new_json = json.dumps({"devices": [_device(neuroncore_ids=[0], lnc=1)]})
        legacy_json = json.dumps([_device(neuroncore_ids=[0, 1], lnc=1)])
        stub, _ = self._stub(
            tmp_path,
            'case "$*" in\n'
            f"  *--output-format*) echo '{new_json}' ;;\n"
            f"  *--json-output*) echo '{legacy_json}' ;;\n"
            "esac",
        )
        empty_path = tmp_path / "no-awk"
        empty_path.mkdir()
        cmd = neuron_ls_json_command(str(stub))
        result = subprocess.run(
            ["/bin/sh", "-c", f"{{ {cmd}; }} 2>&1"],
            capture_output=True,
            text=True,
            timeout=30,
            env={"PATH": str(empty_path)},
        )

        assert NeuronLsReport.from_stdout(result.stdout).total_physical_cores == 2

    def test_warning_line_with_invalid_utf8_is_skipped(self, tmp_path):
        # The shape check reads bytes (LC_ALL=C), so an undecodable byte in a warning line does not
        # turn a good answer into a fallback whatever the host's locale.
        new_json = json.dumps({"devices": [_device(neuroncore_ids=[0], lnc=1)]})
        stub, log = self._stub(
            tmp_path,
            'case "$*" in\n'
            f"  *--output-format*) printf 'WARNING: \\377 bad byte\\n%s\\n' '{new_json}' ;;\n"
            '  *--json-output*) echo "legacy should not run" ;;\n'
            "esac",
        )
        subprocess.run(
            ["/bin/sh", "-c", neuron_ls_json_command(str(stub))],
            capture_output=True,
            timeout=30,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"},
        )

        assert "--json-output" not in log.read_text()


class TestStripNeuronLsWarnings:
    """Only leading ``WARNING:`` lines are skipped; any other text stays and still fails to parse."""

    def test_skips_leading_warning_lines_and_makes_crlf_lf(self):
        stripped = strip_neuron_ls_warnings(f"WARNING: {_WARNING_TEXT}\r\n\r\n  WARNING: two\r\n[\r\n1]\r\n")
        assert stripped.skipped == (f"WARNING: {_WARNING_TEXT}", "WARNING: two")
        assert stripped.text == "[\n1]\n"

    @pytest.mark.parametrize(
        "stdout", ["[]", "note\nWARNING: x\n[]", "[\nWARNING: x\n]", "warning: x\n[]", "note: WARNING: x\n[]"]
    )
    def test_leaves_everything_else(self, stdout):
        stripped = strip_neuron_ls_warnings(stdout)
        assert stripped.skipped == ()
        assert stripped.text == stdout

    def test_output_of_warnings_only_leaves_nothing(self):
        assert strip_neuron_ls_warnings("WARNING: x\r\nWARNING: y") == StrippedNeuronLsOutput(
            "", ("WARNING: x", "WARNING: y")
        )


class TestLooksLikeJson:
    """Shape check that decides whether a neuron-ls attempt produced a payload or a complaint."""

    @pytest.mark.parametrize("stdout", ['{"devices": []}', "[]", "  \n [1]", '\n{"a": 1}', "WARNING: x\r\n[]"])
    def test_accepts_json_payloads(self, stdout):
        assert looks_like_json(stdout)

    @pytest.mark.parametrize(
        "stdout",
        ["", "   ", "unknown flag `output-format'", "usage: neuron-ls", "null", "WARNING: x", "note\nWARNING: x\n[]"],
    )
    def test_rejects_non_payloads(self, stdout):
        # "null" is valid JSON but never a device list, so treating it as a miss is intended.
        assert not looks_like_json(stdout)


class TestNeuronLsReportFromStdout:
    """One parser for both neuron-ls JSON formats: the newer object (with instance-level info,
    including the multi-node deployment) and the legacy bare device list."""

    def test_parses_instance_format_with_multi_node_deployment(self):
        stdout = json.dumps(
            {
                "instance_info": {
                    "instance_type": "trn3-dev1.48xlarge",
                    "instance_id": "i-05aa9dd8c8eba4ae4",
                    "logical_neuroncore_config": 2,
                    "ultraserver_info": _ULTRASERVER_INFO,
                },
                "devices": [_device(0), _device(1)],
            }
        )
        report = NeuronLsReport.from_stdout(stdout)
        assert len(report.devices) == 2
        assert [d.instance_type for d in report.devices] == ["trn3-dev1.48xlarge"] * 2
        assert report.logical_host_id == "4569742665279272783"
        assert (report.logical_host_rank, report.logical_host_size) == (2, 4)
        assert report.total_physical_cores == 16  # 2 devices * 4 neuroncore_ids * lnc 2

    def test_single_node_host_reports_no_deployment(self):
        # A host outside a multi-node deployment omits ultraserver_info; its devices still parse.
        stdout = json.dumps({"instance_info": {"instance_type": "trn2.48xlarge"}, "devices": [_device(0)]})
        report = NeuronLsReport.from_stdout(stdout)
        assert len(report.devices) == 1
        assert report.devices[0].instance_type == "trn2.48xlarge"
        assert report.logical_host_id is None

    def test_device_level_instance_type_wins_over_instance_info(self):
        stdout = json.dumps(
            {
                "instance_info": {"instance_type": "trn2.48xlarge"},
                "devices": [_device(0, instance_type="trn3-dev1.48xlarge")],
            }
        )
        assert NeuronLsReport.from_stdout(stdout).devices[0].instance_type == "trn3-dev1.48xlarge"

    def test_instance_format_without_instance_type_leaves_it_empty(self):
        stdout = json.dumps({"instance_info": {}, "devices": [_device(0)]})
        assert NeuronLsReport.from_stdout(stdout).devices[0].instance_type == ""

    @pytest.mark.parametrize("ultraserver_info", [None, {}, {"ultraserver_id": ""}, {"ultraserver_size": 4}])
    def test_deployment_membership_requires_an_id(self, ultraserver_info):
        # The id alone decides membership: without it there is no deployment to join, whatever
        # else the host reports.
        stdout = json.dumps(
            {"instance_info": {"ultraserver_info": ultraserver_info}, "devices": [_device(0)]},
        )
        report = NeuronLsReport.from_stdout(stdout)
        assert (report.logical_host_id, report.logical_host_rank, report.logical_host_size) == (None, None, None)

    def test_deployment_is_reported_whatever_the_mode_is(self):
        # An unset/undecided mode still names a deployment — the id is what groups hosts.
        stdout = json.dumps(
            {
                "instance_info": {"ultraserver_info": {**_ULTRASERVER_INFO, "ultraserver_mode": "unset"}},
                "devices": [_device(0)],
            }
        )
        assert NeuronLsReport.from_stdout(stdout).logical_host_id == "4569742665279272783"

    def test_parses_legacy_device_list_without_a_deployment(self):
        # Legacy --json-output carries no instance-level info, so the deployment is unknown (None)
        # rather than wrongly reported as single-node.
        report = NeuronLsReport.from_stdout(json.dumps([_device(0, instance_type="trn2.48xlarge")]))
        assert [d.neuron_device for d in report.devices] == [0]
        assert report.devices[0].instance_type == "trn2.48xlarge"
        assert report.logical_host_id is None
        assert report.total_physical_cores == 8

    @pytest.mark.parametrize("stdout", ["[]", "{}", "null"])
    def test_empty_output_yields_no_devices(self, stdout):
        report = NeuronLsReport.from_stdout(stdout)
        assert report.devices == []
        assert report.total_physical_cores == 0

    def test_instance_format_without_devices_yields_no_devices(self):
        report = NeuronLsReport.from_stdout(json.dumps({"instance_info": {"ultraserver_info": _ULTRASERVER_INFO}}))
        assert report.devices == []
        assert report.logical_host_id == "4569742665279272783"

    def test_malformed_output_raises(self):
        # The caller decides what an unreadable host means; the parser does not guess.
        with pytest.raises(json.JSONDecodeError):
            NeuronLsReport.from_stdout("neuron-ls: unrecognized option")
        with pytest.raises(ValueError, match="unexpected neuron-ls JSON type"):
            NeuronLsReport.from_stdout("42")

    def test_leading_warning_lines_are_skipped_and_logged(self, caplog):
        stdout = f"WARNING: {_WARNING_TEXT}\r\n" + json.dumps({"devices": [_device(0)]}).replace(", ", ",\r\n")
        with caplog.at_level(logging.WARNING, logger="test.utils.common_dataclasses"):
            report = NeuronLsReport.from_stdout(stdout)
        assert report.total_physical_cores == 8
        assert [r.getMessage() for r in caplog.records] == [
            f"Skipped a neuron-ls warning line before its JSON: {f'WARNING: {_WARNING_TEXT}'!r}"
        ]

    def test_skipped_lines_are_logged_escaped(self, caplog):
        # A stray CR (left by a CR CR LF ending) or an escape sequence must not reach the log raw.
        with caplog.at_level(logging.WARNING, logger="test.utils.common_dataclasses"):
            NeuronLsReport.from_stdout("WARNING: x\x1b[2J\r\r\n[]")
        assert [r.getMessage() for r in caplog.records] == [
            "Skipped a neuron-ls warning line before its JSON: 'WARNING: x\\x1b[2J\\r'"
        ]

    @pytest.mark.parametrize("prefix", ["note: x\n", "note: x\nWARNING: y\n", "WARNING: y\nnote: x\n", "WARNING: y\n"])
    def test_other_text_with_warning_lines_still_raises(self, prefix):
        with pytest.raises(json.JSONDecodeError):
            NeuronLsReport.from_stdout(prefix + (json.dumps([_device(0)]) if "note" in prefix else ""))
