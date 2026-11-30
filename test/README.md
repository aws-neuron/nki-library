# NKI Library Test Framework

Documentation and tools for testing NKI Library kernels.
## Set up

Run the following commands from the root of your Git checkout. No separate package build is needed before local tests.
The development Make targets require [uv](https://docs.astral.sh/uv/getting-started/installation/).
They use the project environment (`.venv`, or an exported `UV_PROJECT_ENVIRONMENT`), not an unrelated activated environment.

```bash
# Create the environment and install locked dependencies.
# Python defaults to the development pin in .python-version.
make install                     # uv sync --frozen --extra test

# Run against the prepared environment without synchronization.
make unit_test                   # test/unit
make compile_test                # fast compile-only gate (trn2,trn3_a0)
make check                       # ty + unit_test + compile_test
make test ARGS="test/integration/nkilib/core/cumsum --test-mode simulation"

# Or call pytest directly.
uv run --no-sync python -m pytest -c test/pytest.ini test/unit
```

Execution targets do not create an environment or install/synchronize dependencies. Use an SDK-compatible source revision as described in the [main README](../README.md).

`wheel`, `install_wheelhouse`, and `clean` use uv and the same project environment. `clean` removes build caches and uninstalls non-editable packages from that environment. `venv` creates an empty environment with `uv venv`; `install` also installs dependencies. `install_neuron` installs the project using the Neuron index without frozen synchronization; it does not imply `--upgrade`.

Conventions:
- `UV=/path/to/uv` selects the uv executable; `UV_PROJECT_ENVIRONMENT` selects the environment. Local uv setup and CodeBuild use the major/minor development pin in `.python-version`; `pyproject.toml` declares the supported Python range. `UV_PYTHON` can override the local setup interpreter within that range. There is no plain-Python Make mode.
- Pytest nodeids remain relative to the `test/` configuration directory, matching the simulator xfail list.
- Type checking targets the project interpreter; set `TY_PYTHON` to check a different environment.
- `unit_test` and `compile_test` retain their standard suite defaults. Use `make test ARGS="path/to/test.py ..."` for selected tests or a different test mode.
- `ARGS="..."` passes ordinary pytest arguments; `MAXPROCS` sets the compile gate worker limit.
- With more than one xdist worker, each worker's OpenMP, OpenBLAS, MKL and numexpr thread pools default to one thread. Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` or `NUMEXPR_NUM_THREADS` to choose another size.
- Standard `PYTEST_ADDOPTS` is honored.

## Directory Structure

```
test/
├── integration/nkilib/core/        # Core kernel tests
│   ├── attention/                  # Attention kernel tests
│   ├── mlp/                        # MLP kernel tests
│   ├── moe/                        # Mixture of Experts tests
│   ├── qkv/                        # QKV projection tests
│   ├── rmsnorm/                    # RMSNorm-Quant tests
│   ├── output_projection/          # Output projection tests
│   ├── router_topk/                # Router Top-K tests
│   ├── cumsum/                     # Cumsum tests
│   ├── embeddings/                 # RoPE embedding tests
│   └── ...
├── unit/                           # Unit tests for framework utilities
├── utils/                          # Test framework utilities
└── docs/                           # Test documentation
```

**Test location convention:** Tests mirror source structure.
- Source: `src/nkilib_src/nkilib/core/mlp/`
- Tests: `test/integration/nkilib/core/mlp/`

## Command Line Interface

### Running Tests

```bash
# Basic test execution
make test ARGS="-k 'test_name' --platform-target trn2 --output-directory <directory_path> --target-host <hostname>"

# Run specific test file
make test ARGS="test/integration/nkilib/core/mlp/test_mlp_tkg.py --platform-target trn2 --output-directory <directory_path>"
```

### Test Mode Options

| Mode | Description | Use Case |
|------|-------------|----------|
| `simulation` | Run kernel on CPU via nki.simulate (no hardware required) | Numerical accuracy validation without hardware |
| `compile-only` | Compile kernel without running on hardware | Quick syntax/structure validation |
| `compile-and-infer` | Compile and run inference on hardware | Full validation (default) |
| `debugger` | Compile with device dumps, run inference, then debug via nki.debug | Interactive kernel debugging (single test only) |

```bash
# Simulation mode (no hardware required, verifies numerical accuracy on CPU)
make test ARGS="test/integration --test-mode simulation -k 'test_name'"

# Compile-only mode (no hardware required)
make test ARGS="test/integration --test-mode compile-only -k 'test_name'"

# Compile and run inference
# no test-mode flag needed, default mode
make test ARGS="test/integration -k 'test_name' --target-host <hostname>"
```

### Profile artifacts and metrics

With hardware profiling enabled, the harness captures an NTFF trace and processes it with
`neuron-explorer view --output-format=parquet --output-file=profiler_db --ingest-only`.
Summary metrics and optional detailed performance analysis share this one export. Multiple
profiled captures produce `profiler_db_0/`, `profiler_db_1/`, etc., under `infer_result/`.
The Explorer binary on the execution host must support this export and its `Summary` table.

`InferenceTime`, `MbuEstimatedPercent`, and `ProfilerMFU` use the last capture's summary.
`ActiveInferenceTime` uses `total_exec_time` (seconds), with IQR filtering across captures;
it is not `total_active_time`, the union of active engine intervals. Existing metric names
and units are retained. Export processing time is recorded as `ProfileParquetGenerationTime`
(previously `ProfileJsonGenerationTime` for the JSON export).

`show-session -j` still produces `show_session_*.json` for per-core device timing. Tensor
outputs used for correctness validation are unchanged. The harness no longer generates or
reads `ntff*.json` for summary metrics.

For scripts, `nkilib_testing.profiler_tables.read_profile_summary(path)` reads the Summary
row. `read_profile_table(path, table)` supports both single-file and numbered-shard tables.
See the [Explorer profile schema](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-explorer/profile-schema-reference.html)
for field definitions. Parquet floating-point values can differ slightly from the JSON
representation; use a tolerance when comparing historical metrics.

### CLI Reference

| Option | Description | Default |
|--------|-------------|---------|
| `--test-mode` | Test execution mode: `simulation`, `compile-only`, `compile-and-infer` | `compile-and-infer` |
| `--output-directory` | Base directory for test artifacts | `neuron_test_output` |
| `--debug-kernels` | Dump additional debug output for kernel debugging | `False` |
| `--force-local-cleanup` | Auto-cleanup test output directory after tests | `False` |
| `--force-local-cleanup-keep` | Artifact types to preserve when using `--force-local-cleanup` (e.g., `metrics`) | `[]` |
| `--metric-output` | Enable metrics collection: `file`, `stdout`, `stderr` | `file` |
| `--coverage` | Default coverage strategy: `singles`, `pairs`, `full` | `singles` |
| `--validation-histograms` | Dump validation reports with histograms | `False` |
| `--platform-target` | Target platform: `trn2`, `trn3`, etc. | `trn2` |
| `--disable-no-tests-failure` | Log warning instead of failing when no tests are collected | `False` |
| `-k "pattern"` | Run tests matching pattern | All tests |
| `-m "marker"` | Run tests with specific marker (e.g., `-m fast`) | All tests |

### Remote Execution Options

For running tests on remote Trainium/Inferentia hosts:

| Option | Description |
|--------|-------------|
| `--target-host <hostname>` | Remote host(s) for test execution |
| `--target-host-file <path>` | JSON file with host definitions |
| `--ssh-config-path <path>` | SSH config file path (default: `~/.ssh/config`) |
| `--skip-remote-cleanup` | Skip cleanup of remote directories after test execution (useful for debugging) |
| `--ssh-host-rotation-patience-seconds <n>` | Longest worst-case queue wait (seconds) a test accepts on a host before trying another; 180 by default, negative disables the rotation. Raise it for a session whose tests declare long hold budgets on few hosts |

### S3 Artifact Options

For large file transfers via S3:

> **Note:** You must have valid AWS credentials configured. Either export `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, or use `--aws-profile` to specify a configured profile in `~/.aws/credentials`.

| Option | Description |
|--------|-------------|
| `--artifact-upload-s3-bucket` | S3 bucket for artifact transfer |
| `--artifact-upload-s3-prefix` | S3 prefix for artifacts (default: `artifacts_tmp`) |
| `--aws-profile` | AWS profile for S3 authentication |
| `--upload-test-outcomes` | Upload test outcomes to S3: `all`, `passed`, `failed` (required for test output upload) |
| `--test-output-s3-bucket` | S3 bucket for test output upload |
| `--test-output-s3-prefix` | S3 prefix for test outputs |

## Writing Tests

### Key APIs

| API | Description |
|-----|-------------|
| `@pytest.mark.coverage_parametrize` | Intelligent test case generation with coverage strategies |
| `KernelArgs` | Main test config: `kernel_func`, `compiler_input`, `kernel_input`, `validation_args`, `inference_args` |
| `CompilerArgs` | Compiler config: `logical_nc_config`, `platform_target`, `additional_cmd_args` |
| `InferenceArgs` | Inference config: `collective_ranks`, `enable_determinism_check`, `num_runs`, `profile_all_runs`, `hold_budget_seconds` (seconds the cores stay locked for the capture: 60 by default, at most 3600) |
| `ValidationArgs` | Golden validation: `golden_output`, `relative_accuracy`, `absolute_accuracy` |
| `LazyGoldenGenerator` | Defers golden computation: `output_ndarray` (shape/dtype), `lazy_golden_generator` (callable) |
| `PerRankLazyInputGenerator` | Per-rank input generation for collectives: `generator_func(rank_id) -> dict` |
| `PerRankLazyGoldenGenerator` | Per-rank golden generation for collectives: `generator_func(rank_id) -> dict` |
| `Orchestrator` | Test executor, provided via `test_manager` fixture |

### Hardware Hold Budget and Multi-Node Requests

On hardware a test's cores are locked for a bounded **hold budget** that covers the capture's launch, execution and
cleanup (compilation, upload and validation are outside it). `InferenceArgs(hold_budget_seconds=N)` declares it per
test: 60 s when undeclared, otherwise any value from the request's minimum (12 s on one host) up to 3600 s. A value
outside that range fails the test before compilation, naming the limit; nothing is clamped and the lock is never
renewed, so a capture that outlives its budget is stopped at its remote deadline with a message that names the budget
and the test that declared it. No environment variable sets the budget; a hardware run that still exports
`MEGA_LOCK_TIMEOUT` is refused before compilation.

A request for more physical cores than one host provides (above 128, e.g. `collective_ranks=256` at `lnc_config=2`)
runs as **one kernel across every host of a multi-node deployment**: the same NEFF launches on each host with the
global ranks laid out per host, and the outputs of every rank are collected and validated. Such a request has a
larger minimum budget (33 s for four hosts: the single-host minimum plus the rendezvous checks and one commit round)
and must use `PerRankLazyGoldenGenerator` for its golden (a golden every rank shares is rejected before compilation).
Not supported for a multi-node request, each rejected before compilation with the option named: a logical NC
configuration other than 2, `profile_all_ranks`, the separation trace mode or a separation pass, the debugger mode,
device dumps, performance analysis, an accuracy run without validation arguments, and setting the runtime's placement
variables in `env_vars`.

### Determinism Checks

Hardware tests enable determinism checking by default: `InferenceArgs()` runs the
kernel **three times** with the same inputs, saves every run's outputs, and compares
them byte-for-byte (on every rank for collectives). Only the last run is profiled
unless `profile_all_runs=True`. Golden-reference accuracy validation still runs.

All saved outputs are transferred and checked locally. Compilation, input generation,
and golden-reference computation run once per test. Repeated execution, output
transfer, and comparison can increase runtime, especially for large outputs.

Use `InferenceArgs(num_runs=N)` to override the number of executions (`N >= 2`
when checking determinism). Existing explicit run counts are preserved. For tests
whose outputs are intentionally nondeterministic, pass
`InferenceArgs(enable_determinism_check=False)` and document why; this defaults to
one execution. Simulation produces only one output and skips determinism checking;
compile-only mode does not execute or validate outputs.

### Coverage Parametrize

The `@pytest.mark.coverage_parametrize` decorator provides intelligent test case generation:

```python
@pytest.mark.coverage_parametrize(
    batch_size=[1, 8, 32],
    hidden_size=[256, 768, 1024],
    dtype=[np.float32, ml_dtypes.bfloat16],
    filter=filter_invalid_combinations,  # Optional: skip invalid combos
    coverage="pairs"  # Coverage strategy
)
def test_my_kernel(test_manager, batch_size, hidden_size, dtype, is_negative_test_case):
    ...
```

**Coverage strategies:**
| Strategy | Description | Test Count |
|----------|-------------|------------|
| `"singles"` | Each parameter value appears at least once | Minimal |
| `"pairs"` | All 2-way parameter combinations covered | Moderate |
| `"full"` | Complete cartesian product | Maximum |

For detailed documentation, see [`docs/coverage_parametrize.md`](docs/coverage_parametrize.md).

### Filter Functions

Filter functions classify parameter combinations:

```python
from test.utils.coverage_parametrized_tests import FilterResult

def filter_invalid_combinations(batch_size, seq_len, dtype=None):
    # Invalid: exceeds memory limits
    if batch_size * seq_len > 65536:
        return FilterResult.INVALID

    # Redundant: valid but not worth testing
    if batch_size == 1 and seq_len == 1:
        return FilterResult.REDUNDANT

    return FilterResult.VALID
```

| FilterResult | Description | Positive Tests | Negative Tests |
|--------------|-------------|----------------|----------------|
| `VALID` | Valid combination | ✓ Included | Not included |
| `INVALID` | Invalid (kernel should reject) | Not included | ✓ Included |
| `REDUNDANT` | Valid but redundant | Not included | Not included |

### Input Generation

Use tensor generators from `test.integration.nkilib.utils.tensor_generators` for consistent input creation. **Always set random seed** (`np.random.seed(42)`) for deterministic tests when using random generation.

Kernel input arrays must not be Fortran-ordered (column-major); `UnitTestFramework.run_test` rejects them. Such arrays are usually created by accident, e.g. by `.T` on a 2D array, `np.broadcast_to(...).astype(...)`, or `.numpy()` on a permuted torch tensor. Wrap the array in `np.ascontiguousarray(...)`; the values do not change.

### Minimal Test Example

```python
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper
from test.integration.nkilib.utils.tensor_generators import gaussian_tensor_generator
from typing import final
import numpy as np
import pytest
import torch

def my_kernel_torch_ref(x):
    return {"y": torch.sum(x, dim=-1)}

@pytest_test_metadata(name="MyKernel", pytest_marks=["my_kernel"])
@final
class TestMyKernel:
    @pytest.mark.fast  # Mark for fast test selection
    @pytest.mark.coverage_parametrize(
        batch=[1, 64, 128],
        hidden=[256, 1024, 2048],
        dtype=[np.float32],
        coverage="singles",
    )
    def test_my_kernel_fast(
        self, test_manager: Orchestrator, platform_target: Platforms, batch, hidden, dtype, is_negative_test_case
    ):
        def input_generator(test_config):
            return {"x": gaussian_tensor_generator()(name="x", shape=(batch, hidden), dtype=dtype)}

        def output_tensors(kernel_input):
            return {"y": np.zeros((batch,), dtype=dtype)}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=my_kernel,
            torch_ref=torch_ref_wrapper(my_kernel_torch_ref),
            kernel_input_generator=input_generator,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target),
            atol=1e-4,
            is_negative_test=is_negative_test_case,
        )
```

`UnitTestFramework` checks the reference against the kernel's signature when it is made, and `run_test` checks the inputs against it, then runs the test with `test_manager.execute(kernel_args)`. Integration tests call `run_test` (or `CollectiveUnitTestFramework.run_test`) rather than `test_manager.execute`, as `test/unit/test_unit_test_framework_enforcement.py` enforces.

For complete examples, see [`test/integration/nkilib/core/cumsum/test_cumsum.py`](integration/nkilib/core/cumsum/test_cumsum.py).

### Test Markers

| Marker | Description |
|--------|-------------|
| `@pytest.mark.fast` | Fast tests with curated test vectors (for compile-only validation) |
| `@pytest.mark.fast(cases=[{...}])` | Fast only for the tests whose parameters match a case, e.g. one platform or one combination of stacked parametrize axes |
| `@pytest.mark.skip_compilation` | Skip compilation phase |
| `@pytest.mark.slow_simulation` | Mark test as slow for CPU simulation (large tensor shapes) |

## Simulation Mode (nki.simulate)

Run tests on CPU without Trainium hardware via `nki.simulate_kernel()`. See `simulation.md` for requirements, limitations, and details.

```bash
make test ARGS="test/integration --test-mode simulation -k 'test_name' -n auto --maxprocesses 64"
```

## Debugger Mode (nki.debug)

Debug kernels by compiling with device dumps enabled, running inference on hardware, then invoking `nki.debug()` on the dumps. This mode:

1. Compiles the kernel with `enable_device_dump=True` (automatically enabled)
2. Runs inference on Trainium hardware to generate debug dumps
3. Disables Python `breakpoint()` calls during compile+infer (restored before debugging)
4. Calls `nki.debug()` on the resulting dumps — no automated validation is performed

**Constraint:** Exactly one test must be selected. Use `-k` to select a single test.

### Debugger CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--debugger-interactive` | `False` | Enable interactive mode for `nki.debug` (requires `-s`) |
| `--debugger-core-id` | `0` | NeuronCore ID to debug |
| `--debugger-replay` | `False` | Skip compile+infer and replay `nki.debug()` against device dumps from a previous run |

The `rtol` and `atol` tolerances are sourced from the test's `ValidationArgs` (`relative_accuracy` and `absolute_accuracy`). If the test has no `ValidationArgs`, defaults of `rtol=1e-2` and `atol=1e-1` are used.

Raw device dumps are saved in the test's `infer_result/debug_output/` folder.

### Inserting breakpoints

Add `breakpoint()` directly into the NKI kernel source code. When the debugger hits it, you can inspect any SBUF tensor's dual values:

```python
# Inside your NKI kernel:
breakpoint()
# Then in the pdb prompt:
# tensor.sim_value   — value computed by the simulator
# tensor.device_value — value captured from the device dump
```

### Interactive mode

Interactive mode launches after kernel execution completes, allowing you to browse all device dumps and find mismatches.

Available commands:

| Command | Description |
|---------|-------------|
| `n`, `next` | Move to the next instruction |
| `p`, `prev` | Move to the previous instruction |
| `g`, `goto <id>` | Jump to instruction by dump_id |
| `m`, `mismatch` | Jump to next mismatch (wraps around) |
| `ls`, `list [s] [e]` | List instructions with status (optional dump_id range) |
| `i`, `inspect` | Show full details of current instruction |
| `c`, `compare` | Show sim, device, and abs diff side-by-side |
| `d`, `diff` | Show diff metrics for all instructions |
| `di`, `diffi [atol]` | Show abs diff tensor with highlighted outliers |
| `sim` | Print sim_value of current instruction |
| `dev` | Print device_value of current instruction |
| `core <0\|1>` | Switch to a different core (LNC=2) |
| `q`, `quit` | Exit the debugger |

## Performance Metrics Collection

Collect performance metrics with `--metric-output`:

```bash
# Collect metrics to files
make test ARGS="--metric-output file -k test_name"

# View collected metrics (stored in test artifact directories)
find neuron_test_output -name "*.json" -path "*/metrics/*" | head -5

# View collected QoR data (CSV format)
cat neuron_test_output/qor_data_*.csv

# Extract specific QoR values from JSON
for f in $(find . -path '*/metrics/*.json'); do
  jq -r '[.TestName, .TpbSgCyclesSum] | @tsv' "$f"
done
```

The CSV contains: `TestName`, `TpbSgCyclesSum` (a duration in **picoseconds**, despite the name — `InferenceTime` in seconds is exactly `TpbSgCyclesSum * 1e-12`), `MbuEstimatedPercent` (memory bandwidth utilization), `ProfilerMFU`, `InferenceTime`.

**Note:** If you just need the resulting metrics file and none of the other test artifacts, you can conserve disk space by using `--force-local-cleanup` along with `--force-local-cleanup-keep metrics`.

### Tips

- **Always rebuild before testing** - Tests run against built artifacts
- **Use parallelism** (`-n auto --maxprocesses 64 --dist worksteal`) - Always use unless <20 test configs

## Reference-vs-NKI accuracy comparison

Use [`test.utils.kernel_comparison`](docs/kernel_comparison.md) to compare named final outputs and intermediates from an FP32 reference, a reduced-precision reference, and an NKI implementation. `ComparisonType` makes dtype-aware, Frobenius-ratio, and exact policies explicit; the default applies a precision-normalized Frobenius error gate (`ratio < 1.1`) to floating/complex outputs and exact comparison to discrete outputs. The module returns a structured JSON-safe report and supports both direct callable execution and independently dumped artifacts.
