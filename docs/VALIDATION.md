# Hardware and local validation

Use `tools/native_validate.py` locally or in GitHub Actions to produce `onyx.ci.v1` JSON and Markdown reports.

| Suite | Checks | H3 model pack |
| --- | --- | --- |
| `contract` | Locked Python dependencies, schema compatibility, tests, CMake build, and Metal CTest | Optional |
| `metal` | Metal CTest and Q4 GEMM | Optional |
| `profiles` | Profile registry and matching matrices, with historical matrices identified separately | Optional |
| `kernel` | Q4 GEMM for a selected variant, shape, and group size | Optional |
| `h3` | Native generation and replay | Required |
| `h3-e2e` | Native generation and community comparison | Required, including community weights for full reproduction |
| `candidate` | Q4 GEMM or AdaLN screen, 1024 replay, then optional end-to-end acceptance | Required |
| `all` | Contract, Metal, and native generation | Required |

Choose `teapot-1024`, `teapot-4096`, or a request JSON via `--case`. Use `metal-only` for a run without image generation. The archived VAE matrix records measurements from an earlier profile registry. Bind a new matrix to the registry SHA-256 used for its run.

The `candidate` suite stops at the first failed gate. It incrementally builds the selected screening target, builds `onyx-native` after screening passes, runs `teapot-1024` by default, and does not run 4K unless `--acceptance-case teapot-4096` is explicit. Select the AdaLN synthetic BF16 bitwise probe with `--screen adaln`. The default `--screen kernel` selects Q4 GEMM. Keep 4K acceptance enabled when the OptimizationCase requires 16 MP latency, memory, or output evidence.

Use `--skip-build` to reuse the current build. Use `-DONYX_ENABLE_MLX=OFF` to validate a build without MLX. For a standalone Metal compiler set `METAL_COMPILER`. To enable real-weight CTest probes pass `-DONYX_Q4_TEST_PACK=/path/to/probe.onxpack`.

Candidate validation checks the dimensions inside both request files before launching the screen. The initial request must be 1024×1024 and optional acceptance must be 4096×4096. Supply `--expect-replay-sha256` with a trusted lowercase PNG digest for a bitwise 1K gate. A mismatch stops the run before 4K. Without this option, repeated runs check determinism only. One run alone cannot establish equivalence. The first result is the first completed check, including a build when required.

## Avoid overlapping native runs

The release runner, A/B comparator and `benchmarks/wait_idle.py` share a process check. It recognizes known probes and `onyx-native` text, DiT and VAE workers. For renamed binaries it checks the stage subcommand and the four common flags `--model`, `--output`, `--profile` and `--weights`. Sampling excludes the measured launcher’s own process tree. The check cannot rule out unrelated GPU workloads or custom interfaces. Exclude samples with overlap or positive swap growth from timing comparisons.

## Hosted and self-hosted workflows

The hosted `CI` workflow checks schema compatibility, Python, the CMake build, Metal probes, Q4 GEMM, and profile evidence. `Native validation` runs via manual dispatch or its weekly schedule on a runner labeled `self-hosted`, `macOS`, `ARM64`, and `onyx-metal`.

Hosted CI exports the locked dependencies (including the reference extra) to a temporary requirements file and installs them from PyPI with `--require-hashes`. This avoids fetching wheels from the mirror recorded in `uv.lock`. The contract suite still runs `uv sync --locked --extra reference` to check the environment and install the project. Local and self-hosted runs keep their existing index configuration.

The reference runner is an Apple Silicon Mac Studio with M5 Max and 36 GB of unified memory, macOS 27, Metal 4, Apple Clang 21, and Metal compiler `32023.921`. Stage and verify model artifacts before running hardware validation. A maintainer reviews contributions before dispatching self-hosted validation at the intended revision.

### Python test stalls

The `contract` and `all` suites launch `uv run python tools/contract_pytest.py`
with a private progress directory and a 60-second stack sampling interval.
The worker invokes pytest with the project configuration. Direct
`uv run pytest` remains available without this supervision.

If the command is still running after 75 seconds, the validator prints
the current phase and recent Python frame locations. The phase tracks
startup, collection, test setup, call, teardown, session finish and exit.
A startup message means the worker has not written its first marker.
A periodic stack can predate the current phase. No Python frames may be
available during interpreter startup or shutdown.

At 300 seconds the validator kills the test process group, records a
failed `python-tests` check with code 124, and exits validation with code 1.
The deadline starts at test launch. Other steps keep their own timeouts.
Descendants that create a separate process group are outside this cleanup.
Look in the Markdown reason for the phase and the JSON check's `log_tail`
for up to 2,000 characters of diagnostics. Stall snapshots omit parameter
IDs, parent directories and raw test output. Ordinary completions retain
the pytest exit code and the last 4,000 bytes of combined output. The
hosted workflow attempts to upload both reports even on failure.

#### Nested replay tests

During contract validation, the subprocess fixture in `tests/test_replay.py`
also records Python stacks inside `python -m onyx.replay` and its synthetic
generator. Only the fixture prepends `tests/replay_watch` to the child
`PYTHONPATH`. The startup hook samples every 30 seconds into a private
directory for that invocation. This does not change production replay
commands or apply a deadline to real image generation.

When the fixture is active, the snapshot shows `[replay]`, `[generator]`
and `[pytest]`. Each nested process contributes at most seven locations
per thread for up to two threads. The 2,000-character total limit and
outer cleanup deadline still apply. Interpret the markers as follows.

- `no startup marker` means no hook record was available. The interpreter
  might not have launched or reached the hook.
- `started` means Python reached the hook. Look for `source_tree_identity`,
  `communicate`, `memory_bytes` or `__exit__` to locate the wait. A generator
  frame can explain why replay is still waiting.
- `atexit` means the hook's exit callback ran. If replay still waits on
  output, check whether a descendant inherited a pipe. The marker alone
  cannot establish that a process exited or identify a pipe owner.

Frames are periodic samples. Startup and exit markers can be newer than
the last stack. The temporary files disappear after each completed replay
or when the validator cleans up after a timeout.

## Model preparation

Follow the [first-image guide](QUICKSTART.md) to download and convert the pinned checkpoint.

The native suites look under `artifacts/models/h3-w4` for these files.

- `manifest.pb`
- `transformer.onxpack` and `text_encoder.onxpack`
- `pdd_fused_heads.safetensors` and `pdd_config.json`
- `vae/diffusion_pytorch_model.safetensors` and `vae/config.json`
- `tokenizer/tokenizer.json`

A report marked `blocked` lists missing prerequisites. A report marked `fail` records the failed command or acceptance check.

## Examples

```bash
python tools/native_validate.py --suite contract
python tools/native_validate.py --suite metal
python tools/native_validate.py \
  --suite kernel --variant tile32 \
  --m 1024 --n 21504 --k 5376 --group 64 --iterations 10 \
  --label local-q4-tile32
python tools/native_validate.py --suite h3 --case teapot-1024 --runs 3 --label local-native-1024
python tools/native_validate.py --suite h3 --case teapot-4096 --label local-native-4096
python tools/native_validate.py \
  --suite candidate --screen adaln --case teapot-1024 \
  --candidate-ready-at 2026-12-01T12:00:00-08:00 \
  --label candidate-adaln-1024
python tools/native_validate.py \
  --suite candidate --screen adaln --case teapot-1024 \
  --acceptance-case teapot-4096 --label candidate-adaln-4k
python tools/native_validate.py --suite all --runs 1 --label local-full
```

Keep the GPU and machine available for the measurement. Give each invocation a unique `--label`, such as `pr-123-q4-tile32`.

## Reports

Reports under `artifacts/ci/` include the source revision, dirty state, target, commands, return codes, durations, and log tails. Every check has ISO 8601 start and finish timestamps plus a monotonic duration. The `timing` object records candidate-ready, first-result, and decision times and the two candidate-ready latencies. Pass `--candidate-ready-at` with a timezone-aware ISO 8601 timestamp when candidate preparation begins before validation; otherwise validation start is the ready time. Kernel reports also include correctness, shapes, and wall-time and GPU medians. Native reports include latency, peak memory, and output hash consistency. Per-run records and PNGs live at `artifacts/benchmarks/onyx-native-h3/<case-id>/<run-id>/`.

Attach the JSON and Markdown files to pull requests or use the workflow artifacts. Include the measured shapes, hardware, output hashes, and any cases still to be verified.

For every precision-sensitive change, also upload the original baseline and candidate PNGs directly to the pull request so reviewers can inspect them without running the model. Keep the request, model, seed, resolution, sampling steps, and execution profile fixed; record both revisions and output hashes beside the images. A hash proves identity, not visual quality, so it does not replace the image evidence. See [Generated-image evidence](../CONTRIBUTING.md#generated-image-evidence).

### Replay peak memory

Replay samples the process tree at entry, after each 20 ms wait and on
shutdown. Each peak is the largest sampled sum across the root and its
visible descendants. Short-lived allocations or entire processes can
fall between polls. Separate peaks may occur at different times.

- `process_peak_rss` comes from psutil. RSS can double count shared pages.
- `process_peak_physical_footprint` uses macOS `proc_pid_rusage` v0.
  Missing API support, a denied tree scan or a missing footprint for
  a still-readable or inaccessible task makes this metric zero with
  source `unavailable` for the run. A task that disappeared during the
  read does not invalidate previous samples.
- `peak_memory_bytes` and the CLI's `peak_bytes` select the physical
  peak when available, otherwise the sampled RSS peak. If sampling
  failed entirely both are zero. `memory_samples` counts nonempty polls.

For older records with zero footprint, compare the RSS metric across
both runs or remeasure. Treat either sum as a process-tree estimate.
The separate release benchmark retains its own rusage reader and
best-effort aggregation.

## Compare H3 runtimes on the same Mac

Use the native build and W4 package from the [quickstart](QUICKSTART.md). Prepare a clean [h3-image-mlx checkout](https://github.com/Anionex/h3-image-mlx/tree/eccdf321cf009e7c636253f7a3a477f076b8314c) at that exact commit under `external/h3-image-mlx`, with its executable in `.venv/bin` inside the checkout and its pinned INT8 weights in `artifacts/models/community-int8`. The community runner checks the pin and file sizes, verifies the weights with the external CLI and validates the hardware against the target. For another Mac, supply its own target file.

```bash
set -e
for size in 1024 4096; do
  case_file="benchmarks/requests/teapot-${size}.json"
  output="artifacts/benchmarks/community-h3-${size}"
  uv run --frozen python benchmarks/run_community.py \
    --case "$case_file" --dit-mode stream --target config/targets/m5-max-36gb.json \
    --warmups 1 --runs 3 --output "$output"
  for phase in first measured; do
    runs=3
    if [ "$phase" = first ]; then runs=1; fi
    uv run --frozen python benchmarks/run_native.py --case "$case_file" \
      --priority performance --target "$output/target.json" \
      --label "native-${size}-${phase}" --runs "$runs"
  done
done
```

Use the external summary in each output directory and the labeled native summaries under `artifacts/benchmarks/onyx-native-h3`. Compare the three measured fresh CLI runs separately from the first run. Verification reads files before generation, and these commands leave OS and modulation caches in place. The first run does not certify a cold cache. Keep all RunRecords, PNGs and failure logs. Report process-tree physical footprint and RSS separately and identify system-wide swap changes. A failed or missing run supplies no latency sample. Diagnose failures from the logs before attributing them to memory pressure. Native W4 and external ConvRot W8A8 have different numerical paths. Validate repeats within each path and inspect image quality across paths.
