# Native inference benchmarks

The measurements below distinguish operator probes from measurements of the full H3 pipeline. Benchmark records include the hardware, run conditions, and output hashes. [Kernel experiment archive](../benchmarks/kernel-experiments/README.md)

[How automated optimization works](LOOP.md#one-edit-three-experiments) · [中文实验解读](zh-CN/LOOP.md#同一条编辑请求的三轮实验)

## Reproduce the current release

The [current release results](../benchmarks/results/current-release.json) compare the two named priorities with dense DiT attention and FP32 VAE decoding, using H3 W4, seed 42, one teapot image and six sampling steps. The benchmark rotates priority order after warming the modulation cache. It measures launcher wall time and samples process-tree physical memory through macOS `proc_pid_rusage`. The public tables use the fastest median time and the lowest median peak memory across the two priorities at each resolution. The sample count is shown beside each result.

The record identifies the clean commit that was benchmarked and the hashes of the binary and Metal library. The release tag adds the published report and documentation. CI fetches release tags and runs `python3 tools/build_release_benchmarks.py --check --published`. For a tagged version, the published JSON must match the tag byte for byte and its source hash must match the tagged build, runtime, configuration, requests and measurement scripts. The tables in both current READMEs and the homepage must still match that record. Development changes carry their own measurements in the PR. For an untagged version, a missing local tag, or plain `--check`, the hash must match the current checkout. Regeneration always uses the current checkout.

Build the native executable from a clean checkout of the release tag. The measured build uses CMake Release with the MLX backend enabled. See the [quick-start guide](QUICKSTART.md) for the Metal toolchain.

```bash
uv sync --frozen --no-dev --extra reference
uvx --from cmake cmake -S . -B .build -DCMAKE_BUILD_TYPE=Release -DONYX_ENABLE_MLX=ON
uvx --from cmake cmake --build .build --target onyx-native --parallel 8

.venv/bin/python benchmarks/run_release_benchmarks.py \
  --models /path/to/h3-w4 --target config/targets/m5-max-36gb.json \
  --runs-1k 3 --runs-4k 3 \
  --output .build/current-release.json
```

Review the output hashes, machine identity, sample counts and swap deltas. A pre-release run uses `--candidate` on the clean source commit. To update the published tables, copy the validated record, including paired image quality results when comparing numerical paths, to `benchmarks/results/current-release.json` and run `python3 tools/build_release_benchmarks.py`. CI checks both READMEs and the project homepage against the result file.

### Both priorities in v0.6.0

The 36 GiB M5 Max ran the six-step teapot at seed 42 with a warm modulation cache, dense attention and FP32 VAE. Each row reports three runs of the same configuration. Use the row for your priority when estimating memory for a given latency.

| Resolution | Priority | End-to-end median | Median peak physical memory |
| --- | --- | ---: | ---: |
| 1024×1024 | `performance` | 10.97 s | 4.79 GiB |
| 1024×1024 | `low-memory` | 23.47 s | 5.17 GiB |
| 4096×4096 | `performance` | 169.43 s | 13.24 GiB |
| 4096×4096 | `low-memory` | 217.56 s | 12.11 GiB |

All 12 accepted runs matched the corresponding v0.5.3 latent and PNG, with no observed native overlap or positive swap delta. We repeated 4K pairs after swap growth and retained the discarded observations under `excluded` in the [release record](../benchmarks/results/current-release.json). The [prompt cache](#reuse-text-conditioning-across-seeds), [paired CLI](#paired-generation-from-the-cli) and [reference editing](#two-block-submission-on-longer-single-reference-hits) studies below use separate workloads or cache settings.

## Block-sparse DiT attention

The v0.5.3 4K comparison (`--compare-attention`) uses the same H3 W4S64 weights, M5 Max with 36 GiB, power and cache conditions, `performance` priority, and FP32 VAE with batch 25. The six PDD evaluations use the same prompt and initial noise in each pair. Three rotated ABBA blocks give six samples per attention mode. The first dense sample from each block enters the release-priority table. The 1K comparison exercises dense fallback and verifies the latent and PNG hashes.

The 0.5.3 schedule runs the original dense graph for the first four PDD evaluations. The final two use spatial radii of 48 and 32 patches, with seven attention heads per dispatch. At both steps the kernel keeps the text prefix and distributed global K/V tiles. The release comparison excludes timing blocks with positive system swap deltas and preserves the excluded measurements. The runner can resume from the last completed block. [Candidate results and final-build operator probes](../benchmarks/results/m5-max-36gb-h3-4k-attention-campaign-v1.json)

The isolated attention probe uses the first block's packed QKV, RMSNorm weights and RoPE tables captured from native 1024², 4096² and reference-extended 4096² requests. The Boolean-mask and block-list arms use the same retained K/V blocks. The probe measures Metal execution and the region including Q/K preparation independently of the end-to-end launcher. [Fixed-mask measurements](../benchmarks/results/m5-max-36gb-h3-4k-attention-block-list-v1.json) · [Task contract and capture command](../kernel-agent/contract-h3-4k-attention.md)

The paired render checks use the teapot, a Moka pot blueprint with lettering, and a forest macro photograph for fine detail. Run each case once per attention mode and compare the matched PNGs with `.venv/bin/python -m benchmarks.measure_attention_quality DENSE.png BLOCK_SPARSE.png`. The release gate checks luminance SSIM and uses paired images to review composition, lettering and texture. [4K lettered blueprint](../benchmarks/requests/attention-lettering-4096.json) · [4K detail scene](../benchmarks/requests/attention-detail-4096.json) · [v0.5.3 raw measurements and paired checks](https://github.com/phantom5125/onyx-infer/blob/v0.5.3/benchmarks/results/current-release.json)

## Mixed-precision VAE FFN

The v0.5.2 BF16 FFN comparison uses the same release build, W4 weights, warmed modulation cache, `performance` priority, and VAE batch of 25. Three rotated ABBA blocks use the same seed and sampling steps at each resolution. The first FP32 result of each block feeds that release's priority table. Every comparison run has a matching DiT latent hash and a repeatable PNG hash within its VAE numerical path.

All four 4K timing spreads across block medians stayed below 1%. The 1K launcher wall-time comparison also passed the drift gate. The 1K BF16 decoder-only spread reached 6.12%.

Compare the PNG outputs with `.venv/bin/python -m benchmarks.measure_vae_quality FP32.png BF16.png`. The comparison reports luminance SSIM, PSNR, RGB8 errors in the whole image and maximum error within tile overlaps. [v0.5.2 release samples](https://github.com/phantom5125/onyx-infer/blob/v0.5.2/benchmarks/results/current-release.json) · [Task contract](../kernel-agent/contract-h3-vae-bf16.md)

## Historical single-image experiments

The teapot benchmarks compared builds `35bc6f9` and `e0b4244` on an M5 Max with 36 GB of unified memory. Each build used its own launcher with the same W4 package, six-step PDD schedule, seed 42, and `max-quality` profile. Measurements alternated between builds after one warmup per build and resolution. The `e0b4244` measurements hit the DiT modulation cache.

| Resolution | Runs per build | Wall time, `35bc6f9` → `e0b4244` | Peak process-tree RSS | Record |
| --- | ---: | ---: | ---: | --- |
| 1024×1024 | 3 | 33.54 → 19.58 s (median) | 1.80 → 1.71 GiB | [1024×1024](../benchmarks/results/campaign-20261123/against-main-1024.json) |
| 4096×4096 | 1 | 323.04 → 227.93 s | 2.66 → 1.91 GiB | [4096×4096](../benchmarks/results/campaign-20261123/against-main-4096.json) |

The newer build overlaps more weight reads with GPU work, gathers AdaLN modulation on the GPU, batches VAE tiles, and caches DiT modulation tables by default. At 4096×4096 the VAE stage took 99.64 s before batching and 28.95 s with batches of 25 tiles. The batched decoder changed 36 of 3,145,728 RGB channel values at 1024×1024 and 653 of 50,331,648 at 4096×4096, each by one 8-bit level. [Generated-image evidence](../benchmarks/results/campaign-20261123/generated-image-evidence.json)

The optional `m5-fast` profile ran in 20.98 s versus 22.71 s for `max-quality` in a separate three-run comparison on the same 1024×1024 request. Peak RSS increased from 1.67 to 3.31 GiB and output image correlation was 0.987. Speed depends on the workload. [Q4 kernel comparison](../benchmarks/results/campaign-20261123/round4-nax-q4-kernel.json)

The [experiment record](../benchmarks/kernel-experiments/local-single-image-20261123.md) documents individual changes and rejected variants. The [benchmark results](../benchmarks/results/campaign-20261123/) include the interleaved samples, comparisons with the earlier streaming baseline, and lettering cases.

## Production and isolated measurements

| Configuration | DiT stage | End-to-end per image | Observation |
| --- | ---: | ---: | --- |
| MPSGraph, streamed weights | 26.6 s | 36.8 s | Production default |
| MPSGraph with LRU | 26.6 s | — | Streaming already overlaps I/O |
| BF16 SIMD with LRU | 37.3 s | About 50 s | Experimental path |
| SIMD, streamed weights | About 41 s | — | Experimental path |

One isolated case measured 26.5 ms for tile16, 15.7 ms for tile32, 5.01 ms for SIMD (11.8 TFLOPS), and 5.26 ms for Steel. Across the measured DiT Q4 shapes, the SIMD candidate was about 5.3× faster than tile16 and 4% faster than Steel. Cached production MPSGraph fuses dequantization and matmul and uses shape-specialized graphs.

### Release 0.3.0 retest

One matching 1024×1024 teapot request per profile used the same W4 pack and seed 42 on M5 Max with 36 GB. The default profile took 44.1 s overall and 33.8 s in the DiT stage. The BF16 SIMD profile took 52.1 s overall and 41.8 s in the DiT stage. The default PNG matched the earlier result byte for byte. SSIM between profiles was 0.9580.

### Reuse DiT timestep modulation tables

The six PDD timesteps and the AdaLN projections depend on the model and schedule. Native DiT computes the 50 block tables and the final-layer table before denoising. With `--modulation-cache <directory>`, it can store their BF16 bytes in a 55.5 MiB entry and reuse them across requests. The cache binds the model file identity, schedule, native build, GPU, and macOS version. Cache writes are atomic and entries carry a payload checksum.

On the 36 GiB M5 Max, the fixed 1024×1024 teapot request gave these medians in three rotated blocks after warmup. Cold entries started in empty cache directories while the OS file cache remained warm.

| Modulation cache | End to end | Native DiT | DiT weight bytes read |
| --- | ---: | ---: | ---: |
| Off | 43.14 s | 32.93 s | 85,656,876,608 |
| First use | 42.96 s | 32.78 s | 85,656,876,608 |
| Hit | 38.21 s | 28.11 s | 59,514,797,120 |

All nine measured requests and both warmups produced the same PNG SHA-256. Peak sampled process-tree RSS was 1.78–1.80 GiB across the three measured configurations. System swap usage was unchanged at sample boundaries.

For a 512×768 native stage check, the uncached, cached, and rebuilt latents had the same byte hash. A payload bit flip forced a rebuild and the following request hit the repaired entry. A 4096×4096 request reused the 1024×1024 modulation entry and matched the PNG from the current uncached baseline byte for byte. [Samples and build identities](../benchmarks/results/m5-max-36gb-dit-modulation-cache-v1.json)

### Cache the repeated DiT weights

These measurements use serial DiT weight reads. The 10 GiB budget (`--dit-cache-mib 10240`) keeps repeatedly read packed weights in memory across sampling steps. The DiT stage reports the applied budget and observed reads.

With the same 1024×1024 request, same native binary, and a warm modulation table, the median of three paired end-to-end runs fell from **30.69 s to 24.96 s**. Native DiT fell from 20.11 s to 16.76 s. The cached runs recorded 2,015 weight hits and read 11,329,849,920 bytes per run, compared with 59,514,797,120 bytes with weight caching off. Peak sampled process-tree RSS rose from 1.79 GiB to 7.09 GiB. All PNGs matched byte for byte and system swap usage was unchanged at sample boundaries.

The 4096×4096 stress run produced the same PNG hash with this budget. It increased system swap by about 853 MiB and took 318.46 s overall, including 105.26 s in VAE. Keep the default weight budget for 16 MP on this machine. [Paired measurements and stress run](../benchmarks/results/m5-max-36gb-dit-weight-residency-v1.json)

## DiT weight prefetch on M5 Max

Profiling the `f8f73f8` streaming baseline on the 36 GiB M5 Max attributed the 33.14 s DiT stage to 14.20 s of weight reads and 12.98 s of Q4 linear operations. The six steps read 85,656,876,608 bytes. Modulated RMSNorm, fused attention, gated activation, and gated residuals accounted for another 3.20 s. The existing one-block prefetch was opt-in and restarted at each sampling-step boundary.

The candidate enables prefetch by default with a zero weight-cache budget and keeps the one-block pipeline active across step boundaries. Three samples per mode used the same binary and request in off/on/on/off/off/on order, with profiling disabled.

| Prefetch | End-to-end samples | Median total | Median DiT | Peak process-tree RSS |
| --- | --- | ---: | ---: | ---: |
| Disabled | 42.34 / 42.24 / 42.16 s | 42.24 s | 32.00 s | 1.794 GiB |
| Enabled | 32.81 / 32.81 / 33.11 s | **32.81 s** | **22.95 s** | 1.794 GiB |

The median fell 22.3% end to end and 28.3% in DiT. All six PNGs had SHA-256 `4160adb7ac0aa777d6cfe8bafaa9284dd0202198a3ea289c377edf8e93b577d1`. Prefetch waits were 17–23 ms per request. A paired 4096×4096 run with the same binary also produced byte-identical PNGs (SHA-256 `0b9761b2416b57639d9fe387a528136c072b867fa54f394399a651be36557e3f`); those single runs are correctness and memory evidence, not a 4K performance claim. Use `--no-dit-prefetch` to isolate serial DiT reads. Use `--no-prefetch-weights` for serial reads in both the text and DiT stages. [Samples, binary hash, and reproduction commands](../benchmarks/results/m5-max-36gb-dit-prefetch-default-v1.json)

## DiT weight prefetch on MacBook Air M4

The 1024×1024 teapot retest used an M4 with 10 GPU cores, 24 GiB of unified memory, macOS 26.2, and battery power. Each configuration had one warmup and three measured runs in rotating order. All runs used the same W4 pack, `max-quality` profile, seed 42, and six PDD evaluations.

| Native binary and setting | End-to-end samples | Median total | Median DiT | Peak process-tree RSS |
| --- | --- | ---: | ---: | ---: |
| 0.3.1 release | 174.98 / 192.19 / 173.26 s | 174.98 s | 143.48 s | 1.79 GiB |
| Prefetch branch, disabled | 179.54 / 196.47 / 171.72 s | 179.54 s | 148.80 s | 1.79 GiB |
| Prefetch branch, enabled | 177.23 / 184.61 / 159.54 s | 177.23 s | 145.17 s | 1.79 GiB |

Enabling prefetch lowered the median by 1.3% on the same binary. The median with prefetch disabled was 2.6% higher than the release. The sample ranges overlap across all three configurations, so this run cannot establish either a repeatable speedup or a default-path regression. An earlier two-sample comparison per mode on AC power measured a 6.5% lower median with prefetch. The two comparisons used different power conditions and sample counts. The separate M5 Max comparison above showed a clear improvement on that device.

All teapot PNG hashes matched. Earlier paired Moka pot and jet engine outputs also matched byte for byte. The Moka pot title remained legible, and the dense Chinese labels retained the same spelling errors in both outputs. The prefetch path reorders weight reads for one block ahead and uses the same numerical path. The memory column reports sampled process RSS. Metal allocations are recorded separately at DiT step boundaries. [Per-run timings, hashes, and build details](../benchmarks/results/m4-air-24gb-dit-prefetch-v1.json)

To measure prefetch with the local W4 package, use the following command. Pass `--no-dit-prefetch` for the control, and alternate the modes for repeated measurements.

```bash
uv run python benchmarks/run_native.py --case benchmarks/requests/teapot-1024.json \
  --label m4-prefetch --target config/targets/m4-air-24gb.json --dit-prefetch
```

## OnyxAdaLN in-place gated residual

Set `ONYX_DIT_METAL_GATE=1` to use the experimental path. The DiT stage reports the effective mode as `metal_gate`. The Metal kernel reads the gate from the per-modality table, evaluates an FP32 fused multiply-add, and writes the BF16 residual in place. The existing indexed MPSGraph RMSNorm reads shift and scale from the same table and skips the standalone six-output gather.

Three interleaved teapot pairs per resolution used one Release build on `a82f0cf`, an M5 Max with 36 GiB, the W4 pack, the `max-quality` profile, a warm modulation cache, prefetch and VAE batch 25.

| Resolution | Native DiT | End to end | DiT peak physical footprint |
| --- | ---: | ---: | ---: |
| 1024×1024 | 13.23 → 12.39 s | 16.80 → 15.96 s | 6.43 → 6.37 GiB |
| 4096×4096 | 181.39 → 171.67 s | 199.44 → 189.61 s | 12.31 → 11.32 GiB |

The isolated 16453-row gate measured 5.50 → 1.47 ms. Both resolutions matched latent and PNG hashes, as did the separate 1024×1024 single-reference edit against the existing indexed path. Overlapping 4K trials were rerun. [Raw samples, build identity and validation](../benchmarks/results/m5-max-36gb-adaln-metal-gate-v1.json)

## Correctness and profiling

MLX reference latents correlated 0.9962 with the native MPSGraph path. MPSGraph and native BF16 SIMD latents correlated 0.9973. Image SSIM against the MLX reference was 0.9812 for native MPSGraph and 0.9553 for native BF16 SIMD. The streamed MLX reference took 225.4 s for this comparison and native MPSGraph took 36.8 s.

- A probe initially interpreted BF16 output as FP16. Correcting the readback recovered agreement with CPU reference, including a Steel runtime check on the `m=69` edge tile.
- On the tested Metal 4 driver, a third encoder that consumed a buffer written by the immediately preceding encoder was silently skipped. A separate output conversion command buffer worked around the issue. Direct BF16 removed the conversion passes.
- FP16 residuals exceeded 65,504 near block 14 and produced NaNs. BF16 kept the range needed by the VAE.
- The isolated MPSGraph result included graph compilation. Production reused compiled graphs and measured roughly 0.4–2 ms for QKV calls that the probe reported at 106 ms.
- An apparent 377 non-finite baseline latent values came from reading FP32 storage as `uint16`. The FP32 values were finite.

`ONYX_SIMD_SKIP_ODD` alternated paths within one run. The measured average was 0.347 s per block on MPSGraph and 0.825 s on SIMD, a 2.38× gap. Cross-check equations agreed within 0.8 s. Thermal drift was +2.6% and +6.8% respectively, leaving a gap in in-context efficiency. Legacy GPU stage counters asserted on the reference device, its runtime did not expose the MTL4 counter-heap selector, and Instruments tracing required Xcode.


## Indexed RMSNorm for text-only AdaLN

Set `ONYX_DIT_INDEXED_NORM=1` for the experimental pure-text path. It indexes shift and scale inside the RMSNorm graphs, then gathers only the two gate tensors for the original MPSGraph residual operations. The native DiT JSON reports the effective `norm_mode` and `gate_mode`.

Three interleaved teapot pairs per resolution used the H3 W4 pack, M5 Max 36 GiB, six PDD steps, seed 42, `max-quality`, warm modulation cache, default prefetch, and VAE batch 25. Both resolutions matched latent and PNG hashes.

| Resolution | Native DiT | End to end | DiT peak physical footprint | DiT max RSS |
| --- | ---: | ---: | ---: | ---: |
| 1024×1024 | 14.39 → 14.31 s | 18.12 → 18.03 s | 6.44 → 6.40 GiB | 1.70 → 1.70 GiB |
| 4096×4096 | 194.52 → 196.21 s | 213.35 → 215.31 s | 12.31 → 11.67 GiB | 1.69 → 1.72 GiB |

The 4K DiT peak physical footprint fell in each pair by 0.43–0.70 GiB. The direction of 4K DiT timing varied across pairs. The observed physical footprint reduction determines the promotion. [Paired samples and verification](../benchmarks/results/m5-max-36gb-dit-indexed-rmsnorm-v1.json)

After the AdaLN Metal gate merged, this campaign rebased onto it and decoupled the two dimensions: `ONYX_DIT_METAL_GATE` no longer forces the indexed gate, and `gate_mode` gains a `metal` value. A repeat paired campaign on that base (AB/BA/AB, same Release binary) measured 1024×1024 14.47 → 14.14 s DiT (−2.3%) and 4096×4096 197.78 → 191.32 s DiT (−3.3%), with the 4K DiT peak physical footprint 12.10 → 11.72 GiB. Latent and PNG hashes matched the v1 campaign and main at both sizes. [Rebase samples and verification](../benchmarks/results/m5-max-36gb-dit-indexed-rmsnorm-rebase-r2.json)

## Bound DiT graph submission depth

`ONYX_DIT_GRAPH_BATCH=1` encodes the existing graphs and Metal residual gates at a block boundary and waits before the next block. Setting the option to `2` allows one submitted block to remain in flight while the next block is encoded. The weight format, numerical outputs, prefetch policy, and default execution path are unchanged.

On the final M5 Max build, clean 4096×4096 samples measured 172.39 → 167.35 s end to end and 153.68 → 148.91 s in DiT for depth 1 versus depth 2. Median DiT peak physical footprint increased from 10.06 to 13.21 GiB, with no swap growth and identical latent and PNG hashes. Depth 2 is the opt-in performance setting; depth 1 is the lower-memory setting. The measured memory headroom did not justify an intermediate-buffer reuse episode. M4 validation remains pending. [Contract](../kernel-agent/contract-dit-graph-batch.md) · [4K evidence](../benchmarks/results/m5-max-36gb-dit-graph-depth-4k-v2-summary.json)

## Rejected experiments

| Experiment | Result |
| --- | --- |
| BK=64 tile | About 10% slower. Extra scalar writes and threadgroup storage outweighed fewer barriers. |
| Scaled FP16 input and output | Correct and 3.4 s slower. Conversion passes and allocations outweighed the FP16 MMA benefit. |
| LRU for MPSGraph | No measured improvement in the compute-bound path. |
| Buffer allocation cache | The 672 measured allocations consumed 17 ms, below the dominant cost. |

## Reproduce

The native sources include `q4_gemm.metal`, `q4_gemm_simd.metal`, and `q4_gemm_steel.metal`. The Steel and cache probes exercise real packed weights. `tools/profile_quality_gate.py` generates candidate images and reports SSIM.

```bash
python -m onyx quantize --source artifacts/models/h3-image-source --component transformer --all-linear --output "$output/transformer.onxpack"
python -m onyx quantize --source artifacts/models/h3-image-source --component text_encoder --all-linear --output "$output/text_encoder.onxpack"
python -m onyx package-w4 --source artifacts/models/h3-image-source --original-manifest artifacts/models/h3-w4-meta/manifest.pb --output "$output"

python3 tools/profile_quality_gate.py --candidate speed-focus
```

Diagnostic environment variables include `ONYX_SIMD_SKIP_ODD=1` for mixed-path measurements, `ONYX_SIMD_NOWAIT=1` for deferred waits, `ONYX_GPU_COUNTERS=1` for counter probes on eligible devices, `ONYX_PREFETCH_THREADS=<n>` for the number of background readers, `ONYX_PREFETCH_TRACE=1` to list each weight that a stage still reads synchronously, and `ONYX_VAE_BATCH=<n>` for the number of VAE tiles per decoder batch, where 1 decodes one tile at a time.

## First-step 1K weight order

In 0.6.0, the M5 Max 36 GiB text-only 1024² `performance` path queues the first MLP projection immediately after QKV in each block during the first denoising step. The prefetch window stays at one block. Later steps, reference edits, other priorities and 4K retain consumer order. The change only reorders reads.

On the same experimental build, three paired blocks of the warm seed-42 teapot request measured 11.025 → 10.934 s for the launcher and 7.252 → 7.171 s for DiT. All measured latents and PNGs matched. The published 0.5.3 results remain tied to that release. [Method and gates](../kernel-agent/contract-dit-first-step.md) · [Raw samples](../benchmarks/results/m5-max-36gb-first-step-queue-v1.json)

## Single-reference DiT submission

On M5 Max 36 GiB, the H3 W4 1024² teapot edit with one gallery teapot reference used dense MPSGraph attention, gathered modulation and six PDD evaluations. The performance priority now queues two blocks within the [tested limits](PROFILES.md#user-priorities).

| Submission | Wall | DiT | DiT peak physical | Process tree peak physical |
| --- | ---: | ---: | ---: | ---: |
| Synchronous | 35.491 s | 29.555 s | 7.30 GiB | 10.84 GiB |
| Depth two | 29.421 s | 23.489 s | 10.15 GiB | 10.84 GiB |

These are medians of three paired block medians after warming both arms. Wall time fell 17.10% and DiT time fell 20.52%. Wall spreads were 0.16% and 0.25%. This comparison used MPSGraph projections. See the [warm NAX measurements](#fp32-scale-nax-for-one-reference) for current performance on a modulation cache hit. All samples matched the original tensor and image hashes. Larger and multi-image cases have no speed claim. [Contract](../kernel-agent/contract-reference-graph.md) · [Measurements and holdouts](../benchmarks/results/m5-max-36gb-reference-graph-v1.json)

## Q/K normalization read order

Keep FC1 directly after QKV in the first 1K scan. Moving the two normalization reads before FC1 lowered the median wall time from 11.865 to 11.842 s but lost two of the three paired blocks. A separate profiled pair showed more wait at the output projection. The ordering experiment changed no output hashes. [Decision and paired measurements](../kernel-agent/contract-dit-norm-prefetch.md)

## Warm DiT weight budget

Use the [header-only planner](../benchmarks/dit_weight_budget.py) for the text-only H3 transformer with a modulation cache hit and six sampling steps. Run it from the project environment.

```bash
.venv/bin/python benchmarks/dit_weight_budget.py artifacts/models/h3-w4/transformer.onxpack --budget-mib 4096 10240
```

The 37,474,155,919-byte pack contains 26,144,144,256 bytes skipped on this path. The cached modulation tables bypass the time embedder and AdaLN projections. The PDD heads come from a separate file. The remaining unique payload is 11,329,849,920 bytes including 1,252,392,960 bytes of F32 scales. Zero-cache prefetch reads 59,514,797,120 bytes because block weights, the patch projection and final norm recur at each step. Both totals match the [native read counters](../benchmarks/results/m5-max-36gb-dit-weight-residency-v1.json) for the historical 10 GiB LRU and zero-cache runs respectively. The LRU limit excludes scales.

The [static plans](../benchmarks/results/h3-dit-weight-budget-v1.json) charge scales once and conservatively reserve every non-block-projection data read, including all six copies of repeated norms and patch weights. Each pinned block holds four projections across six steps. Streaming reserves three additional blocks for the previous GPU submission, current encoding and next prefetch. A null block count means the budget cannot cover this reservation. The runtime still requires a zero cache budget for prefetch.

| Projection recipe | Weight budget | Pinned blocks | Stream slots | Estimated six-step read bytes |
| --- | ---: | ---: | ---: | ---: |
| W4 | 4 GiB | 10 | 3 | 49,881,005,120 |
| W4 | 10 GiB | 43 | 3 | 18,089,491,520 |
| W3 FFN estimate | 4 GiB | 12 | 3 | 41,017,916,480 |
| W3 FFN estimate | 10 GiB | 50 | 0 | 9,900,768,320 |

The W3 estimate assumes tightly packed three-bit values for the 50 blocks' FC1 and FC2 matrices with unchanged group size and F32 scales. The token refiner stays W4. There is no W3 runtime in this comparison. These estimates exclude allocator overhead, other files, modulation tables, activations and GPU workspace. Measure those costs at each resolution before judging device fit. Read bytes alone cannot establish latency, swap or image quality.

## VAE output precision and DiT buffer reuse

Two M5 Max 36 GiB experiments at `0059ecb` left both execution paths unchanged. Each comparison used three paired blocks after warmup. The numbers below are medians of the three block medians.

| Experiment | Control | Candidate | Decision |
| --- | ---: | ---: | --- |
| 4K fixed-latent VAE with BF16 FFN input | 15.569 s | 15.375 s | Keep the original output projection |
| 1K teapot, warm dense DiT | 7.625 s | 7.566 s | Keep allocation per read |

The [VAE probe](../kernel-agent/contract-vae-w2.md) reduced cumulative output projection time from 3.648 to 1.620 s including packing. Overall VAE improvement was smaller than the candidate's spread. Physical peak grew by 0.236 GiB, PNG hashes changed and the 1K timing series failed the stability check. The existing `bf16-ffn` profile still uses its regular output projection. [Timing and quality measurements](../benchmarks/results/m5-max-36gb-vae-w2-v1.json)

The [buffer probe](../kernel-agent/contract-dit-buffer-pool.md) reused 1,188 of 1,200 block projection buffers at a constant read volume of 59,514,797,120 bytes. Whole-request time moved from 11.651 to 11.500 s, but DiT time increased in two blocks and exposed prefetch waits grew. The 578,027,520-byte pool excluded scales and other tensors. [Timings, wait counters and output hashes](../benchmarks/results/m5-max-36gb-dit-buffer-pool-v1.json)

## Rank DiT blocks by foreground waits

Use a trace from the same model, request, device and execution settings as the proposed experiment. The planner accepts the [archived H3 trace](../benchmarks/results/m5-max-36gb-dit-read-diagnostics-v1.json). For an `onyx.ab-compare.v1` report, collect with `ONYX_DIT_WEIGHT_PROFILE=1` and `--measure-dit`, then also specify `--arm NAME`. Only the selected arm is considered. The input must include measured swap and process overlap, use a warm modulation cache with zero-cache prefetch, and reproduce one PNG hash across the profiled samples.

```bash
.venv/bin/python benchmarks/dit_weight_budget.py artifacts/models/h3-w4/transformer.onxpack \
  --budget-mib 4096 \
  --read-profile benchmarks/results/m5-max-36gb-dit-read-diagnostics-v1.json
```

For each profiled request, sum the blocked prefetch times of all tensors under each `blocks.N.` prefix, including scales. Rank by the median sum across requests, breaking ties by ascending block index. Missing groups contribute zero. Each W4 plan that fits the budget gets a `candidate_blocks` list. This command only generates a plan. It never changes generation settings.

The three archived profiles rank blocks 1, 42, 14, 37, 20, 41, 49, 33, 26 and 44 first. These scores include the first use, which retention cannot avoid. Median first-step wait was 1.455 s. The remaining five steps together accounted for only 0.050 s. Use the ranking to select a test set and measure the actual effect separately.

### 4 GiB shared transformer budget

On M5 Max 36 GiB, the [private W4 experiment](../kernel-agent/contract-dit-joint-budget.md) retained the four projections of the ten highest-ranked blocks under a shared 4 GiB payload limit. The comparison used a synchronous LRU with the same 1,926,758,400-byte admission limit and the same total cap. Scales and outstanding reads counted toward the total in both budgeted arms. The instrumented zero-cache control tracked the same allocations without imposing a cap.

| Warm 1024² performance mode | Read GB | DiT seconds | Wall seconds | Peak process tree GiB |
| --- | ---: | ---: | ---: | ---: |
| Default prefetch | 59.51 | 7.402 | 11.320 | 4.82 |
| Ten pinned blocks with prefetch | 49.88 | 7.462 | 11.289 | 6.60 |
| Fixed LRU | 59.51 | 7.734 | 11.619 | 6.04 |

The 200 retained projection hits saved 9.63 GB per request. DiT slowed in all three blocks and the 31 ms difference in launcher time fell within observed variation. Keep default prefetch. The experimental cache and limit switches are absent from the runtime. [Measurements](../benchmarks/results/m5-max-36gb-dit-joint-budget-v1.json)

## Reuse text conditioning across seeds

During development of 0.6.0, the [opt-in text cache](QUICKSTART.md#reuse-a-prompt-across-seeds) reduced median complete 1K generation from 11.260 to 8.693 s for repeated teapot prompts on M5 Max 36 GiB. This 22.8% reduction applies to warm hits. A single initial cache miss took 11.242 s. The performance priority used dense attention, FP32 VAE and warmed modulation tables. Across three interleaved blocks, seeds 42, 43 and 44 each produced the same latent and PNG with reuse on and off. Median sampled process tree peak was 4.775 and 4.816 GiB respectively. [Experiment](../kernel-agent/contract-text-conditioning.md) · [Raw observations](../benchmarks/results/m5-max-36gb-text-cache-v1.json)

## Reuse VAE parameters before reference sampling

Onyx 0.6.0 supports an [optional VAE cache](PROFILES.md#reference-vae-conditioning). On M5 Max 36 GiB, three interleaved blocks with two warm vision entries measured 2.201 s per preparation subprocess without posterior reuse and 0.240 s on hits (89.1% lower). The input pair used the gallery moka pot and teapot, reversing order in block three. Reusing parameters preserved the original conditioning tensors across seeds 42–44. Duplicate and rectangular inputs also passed a separate check. Full-edit hashes matched the archived fixture. The two full edits had different DiT modulation cache states, so these timings support a preparation-stage claim only. [Experiment](../kernel-agent/contract-reference-moments.md) · [Raw observations](../benchmarks/results/m5-max-36gb-reference-moments-v1.json)

## Text encoder QKV projection

Keep the separate Q, K and V projections. Streaming the same W4 rows and
FP32 scales into combined buffers reduced text Q4 dispatches from 350 to
250 while leaving counted weight reads at 13.714 GB. The M5 Max 36 GiB
1K teapot replay with text caching disabled measured 10.9126 → 10.9138 s
under the performance policy and 10.8767 → 10.8982 s with text batching
forced. Both modes matched all 50 layers' slices, final embeddings and
release image hashes. The combined layout is available only as an archived
[experiment](../kernel-agent/contract-text-qkv.md).
[Raw measurements](../benchmarks/results/m5-max-36gb-text-qkv-v1.json)

## Share one encoder scan across two prompts

A benchmark on M5 Max 36 GiB streamed each H3 W4 layer once for two
distinct prompts, then dropped its scales after both graph submissions
finished. The first trial kept the scales and exceeded its memory limit.
The revised version reduced time to two 1024² images from 21.846 to
19.118 s versus serial generation (12.49%), and from 20.249 to 19.118 s
versus encoding both independently up front (5.59%). The first image
arrived 187 ms later than serial generation. Sampled peak rose from
4.809 to 4.904 GiB. The test used direct native stages with batched text
graphs and prepared inputs. The subsequent CLI study includes launcher overhead.
[Method and limitations](../kernel-agent/contract-text-pair.md) ·
[Raw observations](../benchmarks/results/m5-max-36gb-text-pair-v2.json)

## Paired generation from the CLI

Introduced in 0.6.0, [`onyx native-pair`](QUICKSTART.md#generate-two-images-together)
uses the shared encoder scan for two ready text-only prompts. The M5 Max
36 GiB teapot and moka pot pair at 1024² took 19.517 s versus 22.368 s
for two serial performance calls, a 12.75% reduction. Median first-image
time rose from 11.077 to 11.164 s and peak physical footprint from 4.848
to 4.940 GiB. This comparison includes both CLI startup and publication.
The first image came later in all three blocks. Use single-image generation
when first-image latency matters. Latent and PNG hashes matched, including
a long prompt, duplicate prompts and equal-length distinct prompts.
[Protocol](../kernel-agent/contract-paired-launch.md) ·
[Results](../benchmarks/results/m5-max-36gb-paired-launch-v2.json)

## Low-memory text scale lifetime

In 0.6.0, the text encoder releases each layer's FP32
scale entries after their last use under `--priority low-memory`.
On M5 Max 36 GiB, peak physical footprint of the standalone encoder fell
from 3.734 to 2.371 GiB for the 69-token teapot and from 4.326 to
2.979 GiB for 2,064 tokens with two prepared references. All embeddings
matched. DiT still set the peak for complete 1024² teapot generation.
Both process trees peaked at 6.392 GiB to three decimals. Complete wall
time moved from 26.487 to 26.589 s, within measured variation.
[Contract](../kernel-agent/contract-low-memory-text-scales.md) ·
[Raw observations](../benchmarks/results/m5-max-36gb-low-memory-text-scales-v1.json)

## Low-memory DiT scale lifetime

The first scale-release implementation dropped four scale entries per
block on text-only 1024² requests with `--priority low-memory` on M5 Max
36 GiB after loading or successfully saving the modulation tables. The
[current path](#serial-dit-read-buffers) reuses the underlying storage.
Each of the next five passes rereads 1,204,224,000 scale bytes across
50 blocks. Refiner scales remain cached. Other paths keep their previous
behavior.

On a cache hit for the seed-42 teapot, median tree peak fell from 6.383 to
5.291 GiB (17.12%) and DiT peak from 6.372 to 5.266 GiB. Median wall
rose from 26.591 to 26.815 s (+0.84%). Two of three blocks were slower.
All 12 final replays matched the published PNG and latent. Storage and
file cache behavior can affect the cost of the additional logical reads.

[Contract and FC1-only comparison](../kernel-agent/contract-dit-scale-residency.md) ·
[Pass traces and interleaved samples](../benchmarks/results/m5-max-36gb-dit-scale-residency-v1.json)

For a successful first cache fill on the same workload, tree peak fell
from 6.460 to 5.355 GiB (17.11%) and DiT peak from 6.433 to 5.338 GiB.
Wall rose from 31.158 to 31.196 s (+0.12%). Each of 12 timed requests
started with a fresh modulation directory. All reproduced the release
latent, PNG and the same BF16 table payload. That experiment retained scales
when caching was disabled or writes failed. The [current disabled-cache
path](#serial-dit-without-a-modulation-cache) also reuses the buffers.
[First-fill contract](../kernel-agent/contract-dit-cold-scales.md) ·
[Traces and cache checks](../benchmarks/results/m5-max-36gb-dit-cold-scales-v1.json)

## Adjacent DiT weight and scale reads

In three warm 1K low-memory profiles on M5 Max 36 GiB, synchronous
DiT reads took a median 6.489 s and buffer allocation took 45.3 ms.
The 200 main-block W4 matrices each immediately precede their FP32
scales in the measured pack. Over six isolated scans, pairing those
reads with `preadv` halved calls from 2,400 to 1,200 at the same
65,028,096,000 bytes. Median scan time moved from 5.181 to 5.200 s.
Two of three blocks were slower. The runtime retains separate reads.
[Probe and decision](../kernel-agent/contract-dit-paired-reads.md) ·
[Baseline profiles and isolated scans](../benchmarks/results/m5-max-36gb-dit-paired-reads-v1.json)

## Serial DiT read buffers

With `--priority low-memory`, text-only 1024² requests on M5 Max 36 GiB
reuse one 77,070,336-byte W4 destination and one 9,633,792-byte FP32
scale destination for main-block projections. This requires serial
weight reads, zero weight cache and individual blocking MPSGraph
submissions. It applies to cache hits, successful first fills and
explicitly disabled caching. Each call reads both ranges again. The
refiner, other devices and resolutions, unavailable caches, failed
saves and performance mode keep their previous behavior. Separate studies cover single-reference
[hits](#low-memory-edits-with-one-warm-reference) and
[successful saves](#serial-buffers-on-single-reference-fills).

| Seed-42 teapot, six evaluations | Wall s | DiT s | Tree peak GiB |
| --- | ---: | ---: | ---: |
| Warm, fresh buffers | 26.725 | 21.361 | 5.301 |
| Warm, reused buffers | 23.977 | 18.647 | 5.165 |
| First fill, fresh buffers | 31.497 | 26.124 | 5.351 |
| First fill, reused buffers | 28.408 | 23.033 | 5.259 |

Median wall fell 10.28% on hits and 9.81% on first fills. Both improved
in all three interleaved blocks. All 24 timed generations matched the
release latent and PNG. The isolated six-pass scan fell from 5.170 to
3.160 s at the same 2,400 reads. Fault counts also fell. The scan alone
cannot attribute all of the end-to-end gain to page faults.

[Contract and probe commands](../kernel-agent/contract-dit-serial-buffers.md) ·
[Raw samples and validation](../benchmarks/results/m5-max-36gb-dit-serial-buffers-v1.json)

## Serial DiT without a modulation cache

With `--priority low-memory --no-modulation-cache`, the same M5 Max
36 GiB text-only 1024² path computes all modulation tables in memory
before sampling. It can then use the same private pair as a cache hit
or a successful fill. The default cache setting is unchanged.

| Seed-42 teapot | Retained scales | Reused buffers | Change |
| --- | ---: | ---: | ---: |
| Wall s | 31.196 | 28.093 | −9.95% |
| DiT s | 25.855 | 22.732 | −12.08% |
| Tree peak GiB | 6.452 | 5.241 | −18.77% |
| DiT peak GiB | 6.401 | 5.201 | −18.74% |

All three blocks improved on all four metrics. All 12 timed generations
matched the release latent and PNG. Logical transformer reads rose from
85,656,876,608 to 91,677,996,608 bytes as scales were reread. Storage
and OS file cache behavior can affect the result.

[Contract and controls](../kernel-agent/contract-dit-no-modulation-cache.md) ·
[Interleaved samples](../benchmarks/results/m5-max-36gb-dit-no-modulation-cache-v1.json)

## Serial text buffer experiment

On the M5 Max 36 GiB low-memory path, reusing 73,728,000 bytes of
projection buffers cut standalone encoder wall time by 19.45% for
consecutive 69-token prompts and 2.09% for 2,064 tokens including
prepared vision. Three earlier short series exceeded 5% spread and
were excluded. The reference timing covers encoding only.

Across 48 interleaved warm 1024² teapot generations the text stage
fell from 3.782 to 3.671 s. Full wall time fell from 23.968 to
23.846 s (0.51%), within the 0.75% baseline spread. The independent
36-request repeat also missed the wall threshold. Tree peak moved
from 5.169 to 5.168 GiB. Every latent and PNG matched. The text
encoder keeps fresh buffers. The DiT reuse policy above is unchanged.

[Decision and experiment patch](../kernel-agent/contract-text-serial-buffers.md) ·
[Raw comparisons](../benchmarks/results/m5-max-36gb-text-serial-buffers-v1.json)

## Python validation stalls

The [contract watchdog](VALIDATION.md#python-test-stalls) identified
the phase and a Python frame in all four deliberate stalls. The old
launcher identified none. In a full deadline exercise the validator
logged the waiting test after 75.3 s, stopped the group at 300.01 s and
saved both failure reports. Median local time on the same 151 tests was
2.434 s before and 2.422 s after. The historical hosted timeouts lack
enough evidence to determine their cause.

[Procedure and limits](../kernel-agent/contract-ci-pytest.md) ·
[Local samples](../benchmarks/results/m5-max-36gb-ci-pytest-v1.json)

## Replay subprocess diagnostics

The original Python watchdog caught pytest waiting for a replay pipe
without showing what the child was doing. The [nested snapshots](VALIDATION.md#nested-replay-tests)
now include the replay and synthetic generator during contract validation.
Both timed-out generator trials showed the live generator frame. The
stock worker showed neither. Median local wall for the eight replay
tests increased from 1.0783 to 1.1149 s (+3.40%). All 96 timed replays
matched the fixture PNG digest. This measures test overhead only.

[Procedure and limitations](../kernel-agent/contract-ci-replay.md) ·
[Timings and controlled stalls](../benchmarks/results/m5-max-36gb-ci-replay-v1.json)

## Replay process-tree memory on macOS

The locked psutil computed USS but exposed no physical footprint.
Using macOS rusage v0 recovered physical peaks in 48/48 timed replays
on M5 Max, up from 0/48. A single child memory read took 1.838 µs
instead of 12.450 µs (−85.24%). The six-test suite took 1.0642 s
instead of 1.0593 s (+0.46%). The change improves measurement coverage.
Inference performance was outside this comparison.

On four 1024² H3 teapot requests, physical peaks agreed with the
release reader within 0.80%. Both output hashes matched the release.
Compare [like memory metrics](VALIDATION.md#replay-peak-memory)
when reviewing historical records that fell back to RSS.

[Procedure and rejected exit check](../kernel-agent/contract-replay-footprint.md) ·
[Raw measurements](../benchmarks/results/m5-max-36gb-replay-footprint-v1.json)

## Low-memory edits with one warm reference

On M5 Max 36 GiB, low-memory 1024² edits with one 32×32 reference
grid and at most 1,185 conditioning tokens can reuse the same two
serial projection buffers on a modulation cache hit. Vision and VAE
conditioning run for each request. A [later study](#serial-buffers-on-single-reference-fills)
extends reuse to successful first fills. Subsequent measurements
extended reuse through 1,536 tokens on [hits](#serial-projection-buffers-on-long-low-memory-cache-hits)
and [with caching disabled](#serial-buffers-for-long-edits-with-modulation-caching-disabled).
Two references can reuse serial buffers on [hits](#serial-projection-buffers-on-two-reference-modulation-cache-hits)
and [with caching disabled](#serial-buffers-for-two-references-with-modulation-caching-disabled).

| Seed-42 teapot, one reference | Stock | Reuse | Change |
| --- | ---: | ---: | ---: |
| Generation wall (s) | 41.352 | 39.447 | −4.61% |
| DiT (s) | 32.990 | 31.134 | −5.62% |
| DiT physical peak (GiB) | 7.219 | 5.974 | −17.25% |
| Process-tree peak (GiB) | 12.156 | 12.156 | +0.003% |

Wall, DiT time and DiT peak fell in all three blocks. All 12 timed
generations matched the reference conditioning, latent and PNG.
Rereading the FP32 scales on five passes adds 6,021,120,000 logical
bytes. Storage and OS cache behavior may affect the gain.

[Method and scope](../kernel-agent/contract-dit-warm-reference.md) ·
[Measurements](../benchmarks/results/m5-max-36gb-dit-warm-reference-v1.json)

## Single-reference preparation

After the warm DiT change, the remaining physical peak occurred
before denoising. Immediately after VAE encoding, MLX reported
1.375 GiB of active buffers and 10.224 GiB of cached free buffers.
Releasing vision weights only moved more bytes into the free cache.
A single flush before VAE encoding still left an 11.91 GiB peak.

For 1024² output and one reference on M5 Max 36 GiB, the low-memory
worker now limits
MLX free-buffer caching to 1,536 MiB. The 1024² teapot edit used a
warm modulation table, one gallery teapot image and seed 42.

| Median | Previous low-memory | Limited cache | Change |
| --- | ---: | ---: | ---: |
| Standalone worker physical peak (GiB) | 12.083 | 5.879 | −51.35% |
| Standalone worker wall (s) | 1.589 | 2.168 | +36.46% |
| Full edit sampled process-tree peak (GiB) | 12.156 | 6.026 | −50.43% |
| Full edit wall (s) | 39.228 | 39.784 | +1.42% |

All three interleaved blocks reduced the full peak. All 12 timed
edits matched the conditioning, embeddings, noise, latent and PNG.
The memory savings cost about 0.56 s per edit. Forcing this limit
on two images added about 1.3 s in isolated checks. A later
[two-reference study](#two-reference-preparation) tested a larger
free-buffer limit. Three or more images keep the standard worker.
On a 4096² edit the DiT peak exceeded 12.9 GiB, so that resolution
also keeps the original worker.

[Procedure and scope](../kernel-agent/contract-reference-preparation.md) ·
[Raw measurements](../benchmarks/results/m5-max-36gb-reference-preparation-v1.json)

## Reference VAE batch order

The low-memory teapot encoder handles 25 tiles in five rows. Each row
runs four tiles together and one separately. Crossing row boundaries
to fill seven batches changed raw FP32 tiles, blended moments and
both sampled latents on the first real image. The standard tests
passed, so the [real-weight probe](../kernel-agent/contract-reference-vae-batches.md#reproduction)
checks these values before a full edit.

Running the same ten batches with full batches first preserved all
tested outputs. Encoder time fell 6.61% and standalone preparation
fell 4.68% on M5 Max 36 GiB. Full 1024² edits took 40.774 vs 40.620 s.
The 0.377% change was smaller than the observed 0.436% spread. The
original order remains in use. [Measured blocks and hashes](../benchmarks/results/m5-max-36gb-reference-vae-batches-v1.json)

## Indexed modulation for low-memory reference edits

After [bounding the preparation cache](#single-reference-preparation),
the low-memory single-reference edit spent about 78% of its time in
DiT. On M5 Max 36 GiB, [eligible low-memory hits](#low-memory-edits-with-one-warm-reference)
through 1,185 tokens index the compact table inside both RMSNorm and gated
residual graphs. This avoids six separate expanded BF16 outputs per
main block. The 1024² seed-42 teapot test used one 32×32 reference
grid, 1,100 conditioning tokens and a warm modulation cache.

| Median | Gathered | Indexed | Change |
| --- | ---: | ---: | ---: |
| AdaLN at 3,148 rows (ms) | 12.240 | 7.892 | −35.52% |
| DiT (s) | 31.985 | 30.718 | −3.96% |
| Full edit (s) | 40.908 | 39.688 | −2.98% |
| DiT physical peak (GiB) | 5.972 | 5.773 | −3.33% |
| Sampled process-tree peak (GiB) | 6.024 | 5.832 | −3.19% |

All three interleaved blocks improved time and physical peaks. All
12 timed edits matched conditioning, embedding, noise, latent and
PNG hashes. The first five short probe runs exceeded 5% spread.
Longer blocks passed at both tested lengths. The full-edit timing
covers only the warm teapot workload. Do not add these percentages
to earlier measurements from different builds.

[Procedure and limits](../kernel-agent/contract-indexed-reference.md) ·
[Measurements](../benchmarks/results/m5-max-36gb-indexed-reference-v1.json)

## Indexed modulation with two graph submissions

The [single-reference submission study](#single-reference-dit-submission)
used gathered modulation in both arms. This experiment compared
gathered and indexed modulation on a table hit at depth two. Both
arms used MPSGraph projections on M5 Max 36 GiB with one 32×32
reference grid, 1024² output, at most 1,185 text and vision tokens,
prefetch and a zero weight cache budget. The [later NAX study](#fp32-scale-nax-for-one-reference)
kept the indexed path and changed the projections.

| Warm teapot edit | Gathered | Indexed | Change |
| --- | ---: | ---: | ---: |
| Two AdaLN blocks, 3,148 rows (ms) | 13.491 | 7.056 | −47.70% |
| DiT (s) | 23.290 | 22.849 | −1.89% |
| Full edit (s) | 28.356 | 27.854 | −1.77% |
| DiT physical peak (GiB) | 10.149 | 9.734 | −4.09% |
| Sampled process-tree peak (GiB) | 10.198 | 9.758 | −4.31% |

The seed-42 teapot used one reference, 1,100 conditioning tokens and
hits in the vision, VAE and modulation caches. All three paired blocks
improved time and peak footprint. The 12 timed edits matched all
tensor and PNG hashes. The speed comparison covers this warm workload
only. Single-reference fills retain gathered modulation in performance priority.
The following study covers two references separately.

[Protocol and scope](../kernel-agent/contract-pipelined-reference.md) ·
[Measurements](../benchmarks/results/m5-max-36gb-pipelined-reference-v1.json)

## Indexed modulation for two references

On M5 Max 36 GiB, performance priority indexes the compact
modulation table on a cache hit for 1024² edits with two 32×32
reference grids and at most 2,216 conditioning tokens. This study
used MPSGraph Q4, prefetch and a zero weight cache budget. The
[later NAX study](#fp32-scale-nax-for-two-references) changed the
projection path while keeping individual submissions.

| Warm edit, Moka pot then teapot | Gathered | Indexed | Change |
| --- | ---: | ---: | ---: |
| AdaLN, 5,203 rows (ms) | 16.426 | 10.506 | −36.04% |
| DiT (s) | 48.727 | 46.751 | −4.05% |
| Full edit (s) | 55.018 | 53.048 | −3.58% |
| DiT physical peak (GiB) | 8.123 | 7.808 | −3.88% |
| Sampled process-tree peak (GiB) | 8.140 | 7.816 | −3.98% |

The seed-42 teapot request used 2,131 conditioning tokens and warm
vision, VAE and modulation caches. All three interleaved blocks
improved time and peak footprint. All 12 timed outputs matched
the original conditioning, embedding, noise, latent and PNG hashes.
Two unstable operator attempts and a cache fill with swap growth
were excluded. The timing claim covers this request and image order.

[Procedure and controls](../kernel-agent/contract-two-reference.md) ·
[Raw measurements](../benchmarks/results/m5-max-36gb-two-reference-v1.json)

## Submission boundaries for two references

Performance priority retains individual submissions for two references.
After [indexing modulation](#indexed-modulation-for-two-references), two
experiments grouped more operations in each submission. Both retained
the 1024² teapot request with the Moka pot first, seed 42, warm caches
and the same MPSGraph projections on M5 Max 36 GiB.

| Experimental boundary | Full edit (s) | DiT (s) | Sampled tree peak (GiB) |
| --- | ---: | ---: | ---: |
| Wait after each block | 53.132 → 47.835 | 46.805 → 41.509 | 7.832 → 9.176 |
| Also wait before the MLP | 53.133 → 49.895 | 46.790 → 43.540 | 7.811 → 8.873 |

Both comparisons used separate interleaved baselines. The wall time
reductions of 9.97% and 6.10% came with 17.15% and 13.59% higher
tree peaks. Every block exceeded the 1% memory allowance. The
experimental patches remain separate from runtime code.

[Probe, decision and reproduction](../kernel-agent/contract-two-reference-submission.md) ·
[Raw measurements](../benchmarks/results/m5-max-36gb-two-reference-submission-v1.json)

## Pairing residuals and norms for two references

A narrower experiment left attention and MLP projections synchronous.
It grouped each indexed residual with the following norm, including
the next table concatenation when crossing a block boundary. On M5
Max 36 GiB, the four operations alone took 7.959 → 6.654 ms at
5,203 rows with identical BF16 outputs.

For the warm 1024² two-reference teapot edit, wall time moved from
53.371 to 53.104 s (−0.50%) and DiT from 47.028 to 46.763 s (−0.56%).
Both gains fell within the observed block spreads of 1.11% and 1.15%.
DiT peak rose from 7.779 to 7.860 GiB (+1.03%), slightly above the
1% allowance. All 12 accepted edits matched the pinned hashes.
The runtime retains individual submissions for two references.

[Decision and reproduction](../kernel-agent/contract-two-reference-resnorm.md) ·
[Raw samples and exclusions](../benchmarks/results/m5-max-36gb-two-reference-resnorm-v1.json)

## FP32-scale NAX for two references

On M5 Max 36 GiB, H3 W4 performance priority uses the existing staged
NAX kernel for eligible block projections when two 32×32 reference
grids fit the 2,216-token conditioning limit. The warm comparison
used 1024² output, prefetch, zero weight cache budget and a modulation
cache hit. Both builds kept indexed modulation and individual submissions.
The [first-fill study](#two-reference-modulation-cache-fills) covers
successful writes separately. The warm edit used 1,200 FP32-scale NAX
projections and eight MPSGraph Q4 calls. Both builds read
59,516,883,008 logical weight bytes.

| Warm teapot edit | MPSGraph | NAX with fallback | Change |
| --- | ---: | ---: | ---: |
| Full edit (s) | 53.333 | 50.401 | −5.50% |
| DiT (s) | 46.979 | 44.051 | −6.23% |
| Sampled process-tree peak (GiB) | 7.810 | 5.676 | −27.32% |
| DiT physical peak (GiB) | 7.798 | 5.699 | −26.92% |

All three interleaved blocks improved on both time and peak memory.
All 12 timed edits matched the pinned conditioning, embedding, noise,
latent and PNG hashes. The timing comparison covers the seed-42
teapot request with the Moka pot first, teapot second, 2,131
conditioning tokens and warm vision, VAE and modulation caches.
The sampled process-tree peak can miss short-lived allocations.

[Operator comparisons and controls](../kernel-agent/contract-two-reference-nax.md) ·
[Raw measurements](../benchmarks/results/m5-max-36gb-two-reference-nax-v1.json)

## FP32-scale NAX for one reference

On M5 Max 36 GiB, H3 W4 performance priority now uses the staged
FP32-scale NAX kernel for eligible single-reference block projections.
The warm comparison used one 32×32 grid, at most 1,185 conditioning tokens,
1024² output, a modulation cache hit, prefetch and a zero weight cache
budget. Both builds used indexed modulation, two-block submission
and the same compiled Metal library.

| Warm teapot edit | MPSGraph | NAX with fallback | Change |
| --- | ---: | ---: | ---: |
| Full edit (s) | 27.705 | 24.086 | −13.06% |
| DiT (s) | 22.767 | 19.123 | −16.01% |
| Sampled process-tree peak (GiB) | 9.788 | 6.241 | −36.24% |
| DiT physical peak (GiB) | 9.763 | 6.231 | −36.18% |

All three interleaved blocks improved both latency and physical
peaks. All 12 timed edits matched the pinned hashes. The candidate
used 1,200 NAX projections and eight MPSGraph Q4 calls. This
comparison covers the seed-42 teapot request with one gallery
teapot image, 1,100 conditioning tokens and warm vision, VAE and
modulation caches. The [first-fill study](#single-reference-modulation-cache-fills)
covers successful writes separately.

[Operator comparisons and controls](../kernel-agent/contract-single-reference-nax.md) ·
[Raw samples](../benchmarks/results/m5-max-36gb-single-reference-nax-v1.json)

## Single-reference modulation cache fills

On M5 Max 36 GiB, performance priority enables FP32-scale NAX for
eligible Q4 projections after successfully saving the modulation
table for a single reference. This comparison used one 32×32 grid,
at most 1,185 conditioning tokens, 1024² output, prefetch, a zero
weight cache budget and the MPSGraph linear backend. Both builds
used gathered modulation and two-block submission. The next cache
hit uses indexed modulation within this bound. The [longer fill
study](#longer-single-reference-fills) covers individual submissions.

| First modulation fill | MPSGraph | NAX with fallback | Change |
| --- | ---: | ---: | ---: |
| Full edit (s) | 32.271 | 28.040 | −13.11% |
| DiT (s) | 27.148 | 22.999 | −15.28% |
| Sampled process-tree peak (GiB) | 10.262 | 6.771 | −34.02% |
| DiT physical peak (GiB) | 10.225 | 6.752 | −33.97% |

All three interleaved blocks improved on time and memory. All 12
timed fills produced the same modulation payload, conditioning,
embedding, initial noise, latent and PNG hashes. Each used an empty
modulation directory and warm vision and VAE caches. The results
cover this seed-42 teapot edit with one gallery teapot image and
1,100 conditioning tokens. Fully cold launches were excluded.

[Operator comparisons and controls](../kernel-agent/contract-single-reference-fill-nax.md) ·
[Raw samples and exclusions](../benchmarks/results/m5-max-36gb-single-reference-fill-nax-v1.json)

## Two-reference modulation cache fills

On M5 Max 36 GiB, H3 W4 performance priority now uses FP32-scale
NAX for eligible projections after a successful modulation cache
write with two 32×32 reference grids. This requires 1024² output,
at most 2,216 conditioning tokens, the MPSGraph linear backend,
prefetch and a zero weight cache budget. Both builds in this study
used gathered modulation and individual submissions. The
[later study](#indexed-modulation-on-two-reference-fills) changed
how fills read the table while keeping NAX enabled.

| Metric | A MPSGraph | B NAX with fallback | Change |
| --- | ---: | ---: | ---: |
| Full edit (s) | 60.117 | 56.537 | −5.96% |
| DiT (s) | 53.707 | 50.142 | −6.64% |
| Sampled process-tree peak (GiB) | 8.208 | 6.112 | −25.54% |
| DiT physical peak (GiB) | 8.308 | 6.089 | −26.72% |

All three interleaved blocks improved time and physical peaks.
The 12 timed fills matched the same modulation payload, conditioning,
embedding, noise, latent and PNG hashes. Each used an empty modulation
directory and warm vision and VAE caches. The measured gain covers
the 2,131-token teapot request with seed 42, Moka pot first and
teapot second. Fully cold launches were excluded. Sampling can miss
brief process-tree peaks.

[Checks and operator measurements](../kernel-agent/contract-two-reference-fill-nax.md) ·
[Raw samples and exclusions](../benchmarks/results/m5-max-36gb-two-reference-fill-nax-v1.json)

## Indexed modulation on two-reference fills

On M5 Max 36 GiB the eligible two-reference performance path now
reads the compact modulation table directly in both norms and
residuals after a successful save. The [NAX fill requirements](#two-reference-modulation-cache-fills)
still apply. Both arms used individual submissions, 1,200 FP32-scale
NAX projections, eight MPSGraph Q4 calls and the same weight reads.

| Metric | A gathered | B indexed | Change |
| --- | ---: | ---: | ---: |
| Full edit (s) | 56.397 | 54.588 | −3.21% |
| DiT (s) | 49.924 | 48.116 | −3.62% |
| Sampled process-tree peak (GiB) | 6.138 | 5.731 | −6.63% |
| DiT physical peak (GiB) | 6.157 | 5.723 | −7.05% |

All three interleaved blocks improved time and physical peaks.
The 12 timed edits matched the pinned conditioning, embedding, noise,
latent and PNG hashes and saved the same table payload. Each used
a fresh modulation directory and warm vision and VAE caches. These
measurements cover the 1024² teapot prompt with seed 42, Moka pot
first, teapot second and 2,131 conditioning tokens. Two partial
blocks with swap growth were excluded and repeated. Tree sampling
can miss short peaks.

[Operator comparisons and controls](../kernel-agent/contract-two-reference-fill-indexed.md) ·
[Raw measurements and exclusions](../benchmarks/results/m5-max-36gb-two-reference-fill-indexed-v1.json)

## Single-reference fill at depth two

At depth two, performance priority keeps gathered modulation on a
single-reference fill and indexed modulation on a hit. Reading the
freshly saved table by index reduced the isolated 3,148-row pair
from 12.541 to 6.781 ms. Both builds used FP32-scale NAX and two
in-flight submissions on M5 Max 36 GiB.

| Metric | A gathered | B indexed | Change |
| --- | ---: | ---: | ---: |
| Full edit (s) | 28.126 | 28.033 | −0.33% |
| DiT (s) | 22.983 | 22.949 | −0.15% |
| Sampled process-tree peak (GiB) | 6.762 | 6.282 | −7.10% |
| DiT physical peak (GiB) | 6.735 | 6.320 | −6.16% |

The experimental variant used less peak memory in all three blocks.
Wall time improved in two of three blocks and the DiT change fell
within the observed spread. This comparison does not establish a
repeatable speedup. All 12 timed 1024² edits matched the pinned
hashes for the seed-42 teapot prompt with one gallery reference,
warm vision and VAE caches and a new modulation directory per edit.

[Decision and operator timings](../kernel-agent/contract-single-reference-fill-indexed.md) ·
[Reproduction patch](../benchmarks/patches/single-reference-fill-indexed-4a51bae.patch) ·
[Raw samples and exclusions](../benchmarks/results/m5-max-36gb-single-reference-fill-indexed-v1.json)

## Longer single-reference fills

In H3 W4 performance priority on M5 Max 36 GiB, one 32×32 grid
with 1,186–1,280 conditioning tokens now uses FP32-scale NAX after
a successful modulation cache save. This requires 1024² output,
MPSGraph linears, prefetch and zero weight cache budget. The
[hit study](#longer-single-reference-hits) extends NAX to warm
tables. Both arms gathered modulation and submitted individually
in this study. [Later measurements](#two-block-submission-on-longer-single-reference-fills)
cover two-block submission on these saves.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 39.553 | 37.315 | −5.66% |
| 1,186 | DiT (s) | 34.472 | 32.305 | −6.29% |
| 1,186 | Sampled tree peak (GiB) | 7.434 | 5.236 | −29.57% |
| 1,186 | DiT physical peak (GiB) | 7.416 | 5.241 | −29.34% |
| 1,280 | Full edit (s) | 40.394 | 38.191 | −5.45% |
| 1,280 | DiT (s) | 35.242 | 33.014 | −6.32% |
| 1,280 | Sampled tree peak (GiB) | 7.468 | 5.292 | −29.13% |
| 1,280 | DiT physical peak (GiB) | 7.453 | 5.280 | −29.15% |

All six interleaved blocks improved time and physical peaks. The
24 timed edits used one gallery teapot, seed 777, lettering prompts,
warm vision and VAE caches and fresh modulation directories. The
table payload and all tensor and PNG hashes matched between builds.
The 1,229-token control verified dispatch and output only. The
sampled tree peak can miss brief allocations.

[Operator measurements and controls](../kernel-agent/contract-long-reference-fill-nax.md) ·
[Prompts, raw samples and exclusions](../benchmarks/results/m5-max-36gb-long-reference-fill-nax-v1.json)

## Serial buffers on single-reference fills

On M5 Max 36 GiB, H3 W4 low-memory 1024² edits with one 32×32
grid and at most 1,185 combined tokens now reuse the main DiT
weight and scale buffers after saving a modulation table. Both
builds in this study used gathered modulation. A [later comparison](#indexed-modulation-on-low-memory-fills)
extended indexed modulation from [hits](#indexed-modulation-for-low-memory-reference-edits)
to successful saves.

| Metric | A retained scales | B serial buffers | Change |
| --- | ---: | ---: | ---: |
| Full edit (s) | 48.352 | 45.553 | −5.79% |
| DiT (s) | 39.336 | 36.492 | −7.23% |
| Sampled tree peak (GiB) | 7.331 | 6.112 | −16.63% |
| DiT physical peak (GiB) | 7.351 | 6.130 | −16.61% |

The seed-42 gallery teapot edit used 1,100 tokens and a fresh
modulation directory per run. Both arms recomputed vision and VAE
conditioning. All four metrics fell in all three interleaved blocks.
All 12 timed edits matched the pinned conditioning, embedding,
noise, latent and PNG hashes. Tree sampling can miss short peaks.

The five later passes reread 6,021,120,000 logical scale bytes in
total. File cache and storage performance may affect latency. The
timings cover one edit on this machine. A [later comparison](#serial-buffers-with-modulation-caching-disabled)
covers disabled caching. For successful saves, multiple references,
other grids and higher resolutions retain the previous behavior.
Failed writes and unavailable caches also retain scales. A [separate study](#serial-buffers-on-longer-low-memory-fills)
covers successful saves at 1,186–1,280 tokens. A [later comparison](#serial-projection-buffers-on-long-low-memory-cache-fills)
extends reuse to successful saves at 1,281–1,536 tokens.

[Method and projections](../kernel-agent/contract-serial-reference-fill.md) ·
[Raw samples and exclusions](../benchmarks/results/m5-max-36gb-serial-reference-fill-v1.json)

## Longer single-reference hits

On M5 Max 36 GiB, H3 W4 performance priority now uses FP32-scale
NAX on modulation cache hits at 1,186–1,280 combined tokens with
the same [requirements as successful saves](#longer-single-reference-fills).
Both arms in this comparison gathered modulation and submitted
individually. A [later study](#indexed-modulation-on-longer-single-reference-hits)
extended indexing to longer hits. [Two-block submission](#two-block-submission-on-longer-single-reference-hits)
was evaluated separately on that indexed path.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 35.201 | 33.100 | −5.97% |
| 1,186 | DiT (s) | 30.254 | 28.153 | −6.95% |
| 1,186 | Sampled tree peak (GiB) | 7.330 | 5.165 | −29.54% |
| 1,186 | DiT physical peak (GiB) | 7.410 | 5.219 | −29.56% |
| 1,280 | Full edit (s) | 36.037 | 33.892 | −5.95% |
| 1,280 | DiT (s) | 30.981 | 28.837 | −6.92% |
| 1,280 | Sampled tree peak (GiB) | 7.396 | 5.207 | −29.59% |
| 1,280 | DiT physical peak (GiB) | 7.377 | 5.226 | −29.15% |

The two lettering prompts used the gallery teapot, seed 777,
1024² output and warm vision, VAE and modulation caches. Each
endpoint improved in all three rotating blocks. All 24 timed
edits matched the pinned tensors and PNGs. Neither build rewrote
its modulation file. Both read the same logical weight bytes.
The sampled process tree can miss brief peaks. Only the two
endpoints support timing claims.

[Operator measurements and controls](../kernel-agent/contract-long-reference-hit-nax.md) ·
[Prompts, raw samples and exclusions](../benchmarks/results/m5-max-36gb-long-reference-hit-nax-v1.json)

## Indexed modulation on low-memory fills

On M5 Max 36 GiB, H3 W4 low-memory 1024² edits with one 32×32
reference grid and at most 1,185 conditioning tokens use
[serial buffers](#serial-buffers-on-single-reference-fills) and
index the table inside both norms and residuals after a successful
save. The [hit path](#indexed-modulation-for-low-memory-reference-edits)
is unchanged.

| Metric | A gathered | B indexed | Change |
| --- | ---: | ---: | ---: |
| Full edit (s) | 45.472 | 44.070 | −3.08% |
| DiT (s) | 36.419 | 35.082 | −3.67% |
| Sampled tree peak (GiB) | 6.101 | 5.903 | −3.25% |
| DiT physical peak (GiB) | 6.089 | 5.859 | −3.78% |

The seed-42 teapot request used one gallery teapot reference,
1,100 tokens and a fresh modulation directory for each edit.
Both arms bypassed vision and VAE caches, reused serial buffers
and read the same logical weight bytes. All three interleaved
blocks improved time and physical peaks. All 12 timed edits
matched pinned tensor, table payload and PNG hashes. Tree
sampling can miss short peaks. Timing applies to this fill
workload. The [performance experiment](#single-reference-fill-at-depth-two)
uses a separate submission policy.

[Procedure and controls](../kernel-agent/contract-low-memory-fill-indexed.md) ·
[Raw samples and exclusions](../benchmarks/results/m5-max-36gb-low-memory-fill-indexed-v1.json)

## Indexed modulation on longer single-reference hits

H3 W4 performance priority now indexes the compact table in
norms and gated residuals on [eligible NAX hits](#longer-single-reference-hits)
with 1,186–1,280 combined tokens. This applies to M5 Max 36 GiB,
1024² output and one 32×32 reference grid. Successful writes
retain gathered modulation. Both arms submitted individually in
this study. [Later measurements](#two-block-submission-on-longer-single-reference-hits)
cover depth two on hits.

| Tokens | Metric | A gathered | B indexed | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 33.415 | 32.026 | −4.16% |
| 1,186 | DiT (s) | 28.358 | 26.967 | −4.91% |
| 1,186 | Sampled tree peak (GiB) | 5.201 | 4.986 | −4.13% |
| 1,186 | DiT physical peak (GiB) | 5.259 | 5.044 | −4.10% |
| 1,280 | Full edit (s) | 34.138 | 32.665 | −4.31% |
| 1,280 | DiT (s) | 29.012 | 27.537 | −5.08% |
| 1,280 | Sampled tree peak (GiB) | 5.281 | 5.005 | −5.24% |
| 1,280 | DiT physical peak (GiB) | 5.244 | 5.003 | −4.60% |

All six interleaved blocks reduced both times and physical peaks.
All 24 accepted edits matched the pinned tensors and PNGs with
unchanged table files. Both builds used the same NAX projections,
weight traffic and depth zero. The sampled tree can miss short
peaks. Timings cover two seed-777 lettering prompts with a gallery
teapot reference and warm vision, VAE and modulation caches.
The 1,229-token control checked dispatch and correctness only.

[Operator measurements and controls](../kernel-agent/contract-long-reference-hit-indexed.md) ·
[Prompts, raw samples and exclusions](../benchmarks/results/m5-max-36gb-long-reference-hit-indexed-v1.json)

## Serial buffers on longer low-memory fills

On M5 Max 36 GiB, H3 W4 low-memory 1024² edits with one 32×32
reference grid at 1,186–1,280 combined tokens now reuse the
[serial projection buffers](#serial-buffers-on-single-reference-fills)
after a successful modulation save. [A later study](#serial-buffers-on-longer-low-memory-hits)
extended reuse to hits in this range. Both arms here gathered
modulation. Later experiments measured indexed modulation on
[fills](#indexed-modulation-on-longer-low-memory-fills) and
[hits](#indexed-modulation-on-longer-low-memory-hits).

| Tokens | Metric | A retained scales | B serial buffers | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 49.057 | 46.343 | −5.53% |
| 1,186 | DiT (s) | 39.735 | 37.109 | −6.61% |
| 1,186 | Sampled tree peak (GiB) | 7.338 | 6.131 | −16.46% |
| 1,186 | DiT physical peak (GiB) | 7.324 | 6.173 | −15.72% |
| 1,280 | Full edit (s) | 49.568 | 46.658 | −5.87% |
| 1,280 | DiT (s) | 40.288 | 37.383 | −7.21% |
| 1,280 | Sampled tree peak (GiB) | 7.415 | 6.187 | −16.56% |
| 1,280 | DiT physical peak (GiB) | 7.445 | 6.224 | −16.40% |

All six paired blocks lowered both times and physical peaks. All
24 timed edits matched the pinned tensors, table payload and PNG.
The sampled tree can miss brief peaks. Each fill rereads an extra
6,021,120,000 logical scale bytes. Latency depends on storage and
file cache state. The timings cover two seed-777 lettering requests
with the gallery teapot, bypassed conditioning caches and a fresh
modulation directory per edit. The 1,229-token control checked
dispatch and correctness only.

[Procedure and projection measurements](../kernel-agent/contract-long-serial-fill.md) ·
[Prompts, raw samples and exclusions](../benchmarks/results/m5-max-36gb-long-serial-fill-v1.json)

## Two-block submission on longer single-reference hits

H3 W4 performance priority now pipelines two DiT blocks on
[eligible indexed hits](#indexed-modulation-on-longer-single-reference-hits)
at 1,186–1,280 combined tokens. This requires M5 Max 36 GiB,
1024² output, one 32×32 grid, MPSGraph linears, prefetch and zero
weight cache budget. [Longer fills](#two-block-submission-on-longer-single-reference-fills)
were evaluated separately.
A submitted individually and B used depth two.

| Tokens | Metric | A | B | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 32.099 | 24.755 | −22.88% |
| 1,186 | DiT (s) | 27.049 | 19.672 | −27.27% |
| 1,186 | Sampled tree peak (GiB) | 4.982 | 6.289 | +26.24% |
| 1,186 | DiT physical peak (GiB) | 5.036 | 6.313 | +25.34% |
| 1,280 | Full edit (s) | 32.694 | 25.266 | −22.72% |
| 1,280 | DiT (s) | 27.613 | 20.089 | −27.25% |
| 1,280 | Sampled tree peak (GiB) | 5.006 | 6.358 | +27.01% |
| 1,280 | DiT physical peak (GiB) | 5.013 | 6.338 | +26.43% |

All six long-prompt blocks reduced both wall and DiT times.
Both gains exceeded the larger spread at each endpoint. Each timed
hit used indexed modulation, 1,200 FP32-scale NAX calls, eight
MPSGraph Q4 calls and 59,516,883,008 logical weight bytes.

The extra block raised median sampled tree peaks by 1.307 and
1.352 GiB over individual submissions. Relative to B at 1,185
tokens (6.301 GiB sampled tree, 6.274 GiB DiT), tree peaks changed
by −0.19% and +0.90% and DiT peaks by +0.61% and +1.02%. All four
medians met the 6.75 GiB and +5% limits. Sampling can miss short
peaks. Median prefetch wait including drain rose from about 0.5 ms
to 47 ms, already included in DiT time.

The comparison used two lettering prompts, seed 777, one gallery
teapot and warm vision, VAE and modulation caches. All 24 timed
edits and 12 shorter control edits matched pinned tensors and PNGs.
Five blocks were repeated after swap growth. The 1,229-token check
covers dispatch and correctness only.

[Protocol and controls](../kernel-agent/contract-long-reference-depth.md) ·
[Raw samples and exclusions](../benchmarks/results/m5-max-36gb-long-reference-depth-v1.json)

## Serial buffers on longer low-memory hits

On M5 Max 36 GiB, H3 W4 low-memory 1024² edits with one 32×32
reference grid at 1,186–1,280 combined tokens now reuse the
[serial projection buffers](#serial-buffers-on-single-reference-fills)
on modulation cache hits, as on [successful saves](#serial-buffers-on-longer-low-memory-fills).
Both arms in this comparison used gathered modulation and blocking
MPSGraph projections. [A later study](#indexed-modulation-on-longer-low-memory-hits)
extended indexing to these hits.

| Tokens | Metric | A retained scales | B serial buffers | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 44.561 | 41.895 | −5.98% |
| 1,186 | DiT (s) | 35.374 | 32.767 | −7.37% |
| 1,186 | Sampled tree peak (GiB) | 7.269 | 6.069 | −16.51% |
| 1,186 | DiT physical peak (GiB) | 7.308 | 6.055 | −17.15% |
| 1,280 | Full edit (s) | 45.148 | 42.677 | −5.47% |
| 1,280 | DiT (s) | 35.888 | 33.386 | −6.97% |
| 1,280 | Sampled tree peak (GiB) | 7.317 | 6.107 | −16.54% |
| 1,280 | DiT physical peak (GiB) | 7.368 | 6.226 | −15.50% |

All six paired blocks lowered both times and physical peaks. All
24 timed edits matched the pinned tensors, table payload and PNG.
The sampled tree can miss brief peaks. Each hit rereads an extra
6,021,120,000 logical scale bytes. Latency depends on storage and
file cache state. The timings cover two seed-777 lettering requests
with the gallery teapot, bypassed conditioning caches and a primed
modulation directory per build. The 1,229-token control checked
dispatch and correctness only.

[Procedure and projection measurements](../kernel-agent/contract-long-serial-hit.md) ·
[Prompts, raw samples and exclusions](../benchmarks/results/m5-max-36gb-long-serial-hit-v1.json)

## Two-block submission on longer single-reference fills

H3 W4 performance priority now pipelines two DiT blocks on
[eligible successful saves](#longer-single-reference-fills)
at 1,186–1,280 combined tokens. This requires M5 Max 36 GiB,
1024² output, one 32×32 grid, MPSGraph linears, prefetch and zero
weight cache budget. Hits at 1,186–1,280 tokens keep indexed
modulation at depth two.
A submitted individually and B used depth two.

| Tokens | Metric | A | B | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 37.655 | 28.763 | −23.62% |
| 1,186 | DiT (s) | 32.419 | 23.527 | −27.43% |
| 1,186 | Sampled tree peak (GiB) | 5.235 | 6.845 | +30.75% |
| 1,186 | DiT physical peak (GiB) | 5.284 | 6.786 | +28.42% |
| 1,280 | Full edit (s) | 38.453 | 29.278 | −23.86% |
| 1,280 | DiT (s) | 33.139 | 23.976 | −27.65% |
| 1,280 | Sampled tree peak (GiB) | 5.356 | 6.917 | +29.14% |
| 1,280 | DiT physical peak (GiB) | 5.349 | 6.865 | +28.35% |

All six long-prompt blocks reduced both wall and DiT times.
Both gains exceeded the larger spread at each endpoint. Each timed
fill used gathered modulation, 1,200 FP32-scale NAX calls, eight
MPSGraph Q4 calls and 85,658,962,496 logical weight bytes.

Median sampled tree peaks rose by 1.610 and 1.561 GiB over
individual submissions. Against B at 1,185 tokens (6.847 GiB sampled
tree, 6.793 GiB DiT), tree peaks changed by −0.03% and +1.02% and
DiT peaks by −0.11% and +1.06%. All four medians met the 7.25 GiB
and +5% limits. Sampling can miss short peaks. Median prefetch wait
including drain rose from 3.151 to 3.210 s and 3.170 to 3.213 s,
already included in DiT time.

The comparison used two lettering prompts, seed 777, one gallery
teapot, warm vision and VAE caches and an empty modulation directory
per edit. All 24 timed edits
and 12 shorter control edits matched pinned tensors and PNGs.
Five block attempts were repeated after swap growth. The 1,229-token check
covers dispatch and correctness only.

[Protocol and controls](../kernel-agent/contract-long-reference-fill-depth.md) ·
[Raw samples and exclusions](../benchmarks/results/m5-max-36gb-long-reference-fill-depth-v1.json)

## Indexed modulation on longer low-memory hits

H3 W4 low-memory priority now indexes the compact table in
norms and gated residuals on [eligible serial hits](#serial-buffers-on-longer-low-memory-hits)
with 1,186–1,280 combined tokens. This applies to M5 Max 36 GiB,
1024² output and one 32×32 reference grid. A [later study](#indexed-modulation-on-longer-low-memory-fills)
extended indexing to successful writes. Both paths submit individually.

| Tokens | Metric | A gathered | B indexed | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 41.711 | 40.368 | −3.22% |
| 1,186 | DiT (s) | 32.573 | 31.245 | −4.08% |
| 1,186 | Sampled tree peak (GiB) | 6.074 | 5.865 | −3.45% |
| 1,186 | DiT physical peak (GiB) | 6.146 | 5.819 | −5.32% |
| 1,280 | Full edit (s) | 42.377 | 41.010 | −3.23% |
| 1,280 | DiT (s) | 33.169 | 31.763 | −4.24% |
| 1,280 | Sampled tree peak (GiB) | 6.107 | 5.902 | −3.35% |
| 1,280 | DiT physical peak (GiB) | 6.100 | 5.860 | −3.92% |

All six interleaved blocks reduced both times and physical peaks.
All 24 accepted edits matched the pinned tensors and PNGs with
unchanged table files. Both builds used the same serial buffers,
weight traffic and depth zero. The sampled tree can miss short
peaks. Timings cover two seed-777 lettering prompts with a gallery
teapot reference, a warm modulation cache and bypassed vision
and VAE caches.
The 1,229-token control checked dispatch and correctness only.

[Operator measurements and controls](../kernel-agent/contract-low-memory-long-hit-indexed.md) ·
[Prompts, raw samples and exclusions](../benchmarks/results/m5-max-36gb-low-memory-long-hit-indexed-v1.json)

## Prefetch wait on single-reference fills

On M5 Max 36 GiB, six profiled H3 W4S64 performance edits with
one reference at 1024² spent a median 3.207 s waiting for weights
before sampling and 57.8 ms across six steps. The 50 AdaLN block
weights accounted for a median 98.17% of total wait. Six reopens
skipped those weights and spent 48.6 ms waiting in total.

Queuing the first two tables before computing the timestep embedding
reduced measured wait by 47 and 77 ms in unprofiled interleaved
runs. At 1,186 tokens the full edit took 28.763 vs 28.711 s.
At 1,280 tokens it took 29.312 vs 29.257 s. Both changes fell
within the observed spread, as did DiT time. All 24 timed outputs
matched. The default still queues the first pair after computing
the embedding. These host waits can overlap GPU work.

[Attribution and comparison](../kernel-agent/contract-reference-fill-wait.md) ·
[Profiles and samples](../benchmarks/results/m5-max-36gb-reference-fill-wait-v1.json) ·
[Rejected order patch](../benchmarks/patches/reference-fill-wait-699fa56.patch)

## Indexed modulation on longer low-memory fills

On M5 Max 36 GiB, H3 W4 low-memory edits at 1024² with one 32×32
reference grid now index the compact modulation table after a
successful first write at 1,186–1,280 combined tokens. Both
builds reused the [serial projection buffers](#serial-buffers-on-longer-low-memory-fills)
and used individual MPSGraph submissions. Indexing eliminates
six expanded BF16 tensors per block.

| Tokens | Metric | A gathered | B indexed | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 46.170 | 44.621 | −3.35% |
| 1,186 | DiT (s) | 36.916 | 35.502 | −3.83% |
| 1,186 | Sampled tree peak (GiB) | 6.151 | 5.936 | −3.50% |
| 1,186 | DiT physical peak (GiB) | 6.265 | 5.882 | −6.11% |
| 1,280 | Full edit (s) | 46.923 | 45.307 | −3.44% |
| 1,280 | DiT (s) | 37.564 | 36.052 | −4.03% |
| 1,280 | Sampled tree peak (GiB) | 6.250 | 5.972 | −4.45% |
| 1,280 | DiT physical peak (GiB) | 6.292 | 5.918 | −5.95% |

All six interleaved blocks reduced both times and physical peaks.
All 24 measured fills matched the pinned tensors and PNGs. Each
edit used 91,680,082,496 logical weight bytes. The samples cover
two seed-777 lettering prompts with a gallery teapot reference,
empty modulation directories and bypassed vision and VAE caches.
Process-tree sampling can miss short peaks.

[Operator measurements and controls](../kernel-agent/contract-low-memory-long-fill-indexed.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-low-memory-long-fill-indexed-v1.json)

## One-block submission with modulation caching disabled

On M5 Max 36 GiB, H3 W4 performance edits with one 32×32 grid,
1024² output and 1,186–1,280 combined tokens were tested with
one DiT block per submission and `--no-modulation-cache`. Each
block finished before the next. The test used MPSGraph linears,
prefetch and zero weight cache budget. The first step computed
modulation tables as needed. Both arms of this study used gathered modulation
and MPSGraph Q4. [A later comparison](#nax-with-modulation-caching-disabled)
changed the projection path at depth one.

| Tokens | Metric | A individual | B one block | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 36.329 | 32.464 | −10.64% |
| 1,186 | DiT (s) | 31.146 | 27.245 | −12.52% |
| 1,186 | Sampled tree peak (GiB) | 7.625 | 8.620 | +13.05% |
| 1,186 | DiT physical peak (GiB) | 7.657 | 8.618 | +12.56% |
| 1,280 | Full edit (s) | 37.270 | 32.967 | −11.55% |
| 1,280 | DiT (s) | 31.985 | 27.686 | −13.44% |
| 1,280 | Sampled tree peak (GiB) | 7.690 | 8.677 | +12.84% |
| 1,280 | DiT physical peak (GiB) | 7.725 | 8.650 | +11.98% |

Both lengths improved wall and DiT time in all three interleaved
blocks. The sampled tree peak rose about 1 GiB in each case.
Sampling may miss short peaks. These results cover two seed-777
lettering prompts with warm vision and VAE caches. All 24 timed
edits matched pinned latents and PNGs. The existing two-block path
through 1,185 tokens remains unchanged.

A separate two-block trial reduced wall time by 15.93% and 16.56%
against its own baseline. Both tree peaks exceeded 10 GiB and
grew over 35%, above the preset limits. We kept the one-block
version for MPSGraph Q4. [Retesting with NAX](#two-block-submission-on-longer-lazy-nax-edits)
changed the decision for eligible edits.

[Contract and controls](../kernel-agent/contract-lazy-reference-depth.md) ·
[One-block samples](../benchmarks/results/m5-max-36gb-lazy-reference-block-v1.json) ·
[Two-block samples](../benchmarks/results/m5-max-36gb-lazy-reference-depth-v1.json)

## Serial buffers with modulation caching disabled

On M5 Max 36 GiB, low-memory H3 W4 edits with one 32×32 grid
at 1024² now reuse serial projection buffers through 1,280
combined tokens with `--no-modulation-cache`. Both arms computed
tables in memory before sampling and used gathered modulation,
blocking MPSGraph Q4 projections and no prefetch. A [later study](#indexed-modulation-with-caching-disabled-in-low-memory-mode)
changed how these edits read the tables. A [separate comparison](#serial-buffers-for-long-edits-with-modulation-caching-disabled)
extended buffer reuse through 1,536 tokens.

| Tokens | Metric | A retain | B reuse | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,100 | Full edit (s) | 51.357 | 47.806 | −6.91% |
| 1,100 | DiT (s) | 41.384 | 38.103 | −7.93% |
| 1,100 | Sampled tree peak (GiB) | 7.328 | 6.114 | −16.57% |
| 1,100 | DiT physical peak (GiB) | 7.396 | 6.134 | −17.06% |
| 1,185 | Full edit (s) | 50.726 | 47.616 | −6.13% |
| 1,185 | DiT (s) | 40.861 | 38.052 | −6.87% |
| 1,185 | Sampled tree peak (GiB) | 7.370 | 6.162 | −16.39% |
| 1,185 | DiT physical peak (GiB) | 7.330 | 6.211 | −15.27% |
| 1,186 | Full edit (s) | 48.980 | 46.574 | −4.91% |
| 1,186 | DiT (s) | 39.793 | 37.359 | −6.12% |
| 1,186 | Sampled tree peak (GiB) | 7.357 | 6.132 | −16.66% |
| 1,186 | DiT physical peak (GiB) | 7.363 | 6.152 | −16.44% |
| 1,280 | Full edit (s) | 49.608 | 47.257 | −4.74% |
| 1,280 | DiT (s) | 40.238 | 37.928 | −5.74% |
| 1,280 | Sampled tree peak (GiB) | 7.409 | 6.194 | −16.40% |
| 1,280 | DiT physical peak (GiB) | 7.402 | 6.226 | −15.88% |

The seed-42 teapot and three seed-777 lettering requests used
one gallery teapot reference and bypassed vision and VAE caches.
All four measures improved in all 12 interleaved blocks. The 48
timed edits matched pinned conditioning, noise, latents and PNGs.
Tree sampling can miss short peaks. Timing depends on storage and
file cache state. Reuse increases scale reads from 200 to 1,200,
adding 6,021,120,000 logical bytes across the five later passes.

[Procedure and projections](../kernel-agent/contract-serial-disabled-reference.md) ·
[Timings, hashes and exclusions](../benchmarks/results/m5-max-36gb-serial-disabled-reference-v1.json)

## NAX with modulation caching disabled

With modulation caching explicitly disabled, H3 W4S64 performance
edits now use FP32-scale NAX for eligible DiT projections at
1,186–1,280 combined text and vision tokens. This requires M5 Max
36 GiB, 1024² output, a single 32×32 reference grid, the MPSGraph
linear backend, prefetch and zero weight cache budget. The first
step still produces tables on demand. In this comparison all six steps gathered
modulation and waited for each block to finish. A [later
comparison](#two-block-submission-on-longer-lazy-nax-edits) changed only the submission depth.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 32.104 | 29.410 | −8.39% |
| 1,186 | DiT (s) | 26.876 | 24.190 | −10.00% |
| 1,186 | Sampled tree peak (GiB) | 8.610 | 5.756 | −33.15% |
| 1,186 | DiT physical peak (GiB) | 8.631 | 5.742 | −33.47% |
| 1,280 | Full edit (s) | 32.695 | 29.889 | −8.58% |
| 1,280 | DiT (s) | 27.358 | 24.615 | −10.03% |
| 1,280 | Sampled tree peak (GiB) | 8.709 | 5.816 | −33.22% |
| 1,280 | DiT physical peak (GiB) | 8.688 | 5.807 | −33.16% |

Both endpoints reduced wall time and DiT time in all three
interleaved blocks. Both median gains exceeded the larger arm
spread. Both physical peaks fell by about a third. The two
seed-777 lettering prompts used one gallery teapot with warm
vision and VAE caches. Each edit read 85,658,962,496 logical
weight bytes. Of 1,208 Q4 calls, 1,200 moved to NAX and eight
stayed on MPSGraph.

Median prefetch wait increased by about 0.38 s at each endpoint.
It is already included in DiT time. Host waits can overlap GPU work.
Separate 1,186-token profiles attributed 832.025 of 833.268 ms
on A and 1,268.730 of 1,270.685 ms on B to step one.
Wait spread is diagnostic. The tree sampler may miss short peaks.

All 24 timed edits matched the pinned hashes. The 1,185-token
control used MPSGraph Q4 with two blocks in flight. A [later
study](#two-block-nax-with-modulation-caching-disabled) changed
those projections to NAX.
The 1,281-token control kept individual submissions.

[Contract and controls](../kernel-agent/contract-lazy-reference-nax.md) ·
[Measurements and exclusions](../benchmarks/results/m5-max-36gb-lazy-reference-nax-v1.json)

## Indexed modulation with caching disabled in low-memory mode

On M5 Max 36 GiB, H3 W4S64 low-memory edits with one 32×32
reference grid, 1024² output and up to 1,280 combined tokens now
index compact BF16 modulation tables with `--no-modulation-cache`.
The runtime computes the tables before sampling. Both norms and
gated residuals read them directly, avoiding six expanded tensors
per block. Modulation caching stays disabled. This requires serial
MPSGraph Q4 projections, no prefetch and zero weight cache budget.
A [later study](#indexed-modulation-for-long-edits-with-caching-disabled) extended indexing through 1,536 tokens.

| Tokens | Metric | A gather | B index | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,100 | Full edit (s) | 45.208 | 43.953 | −2.77% |
| 1,100 | DiT (s) | 36.233 | 35.000 | −3.40% |
| 1,100 | Sampled tree peak (GiB) | 6.090 | 5.896 | −3.19% |
| 1,100 | DiT physical peak (GiB) | 6.053 | 5.854 | −3.29% |
| 1,185 | Full edit (s) | 46.170 | 44.864 | −2.83% |
| 1,185 | DiT (s) | 36.996 | 35.685 | −3.54% |
| 1,185 | Sampled tree peak (GiB) | 6.156 | 5.931 | −3.66% |
| 1,185 | DiT physical peak (GiB) | 6.163 | 5.894 | −4.36% |
| 1,186 | Full edit (s) | 46.304 | 44.973 | −2.87% |
| 1,186 | DiT (s) | 37.090 | 35.778 | −3.54% |
| 1,186 | Sampled tree peak (GiB) | 6.136 | 5.930 | −3.36% |
| 1,186 | DiT physical peak (GiB) | 6.131 | 5.872 | −4.22% |
| 1,280 | Full edit (s) | 46.913 | 45.487 | −3.04% |
| 1,280 | DiT (s) | 37.628 | 36.190 | −3.82% |
| 1,280 | Sampled tree peak (GiB) | 6.176 | 5.967 | −3.39% |
| 1,280 | DiT physical peak (GiB) | 6.208 | 5.926 | −4.55% |

Across the four requests, wall time fell 2.77–3.04% and DiT
time fell 3.40–3.82%. All 12 interleaved blocks reduced both times.
Median savings exceeded the larger arm spread at every length.
Sampled process-tree peaks fell 3.19–3.66%. DiT physical peaks
fell 3.29–4.55%. Sampling may miss brief peaks. Storage and file
cache state can affect timing.

All 48 timed edits matched pinned hashes. The 1,100-token teapot
request used seed 42. The other three lettering requests used
seed 777. All used one gallery teapot, six dense steps, bypassed
vision and VAE caches and FP32 VAE. Both builds reused serial
buffers and read 91,680,082,496 logical weight bytes per edit.

[Contract and controls](../kernel-agent/contract-disabled-reference-indexed.md) ·
[Timings, hashes and exclusions](../benchmarks/results/m5-max-36gb-disabled-reference-indexed-v1.json)

## Two-block NAX with modulation caching disabled

H3 W4S64 performance edits with `--no-modulation-cache` now use
FP32-scale NAX for eligible projections through 1,185 combined text
and vision tokens. This requires M5 Max 36 GiB, 1024² output, one
32×32 reference grid, the MPSGraph linear backend, prefetch and
zero weight cache budget. The first step still produces modulation
tables on demand. All six steps use gathered modulation and keep
two blocks in flight.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,100 | Full edit (s) | 29.722 | 26.513 | −10.80% |
| 1,100 | DiT (s) | 24.700 | 21.476 | −13.05% |
| 1,100 | Sampled tree peak (GiB) | 10.298 | 6.704 | −34.90% |
| 1,100 | DiT physical peak (GiB) | 10.255 | 6.656 | −35.09% |
| 1,185 | Full edit (s) | 30.225 | 27.042 | −10.53% |
| 1,185 | DiT (s) | 25.080 | 21.910 | −12.64% |
| 1,185 | Sampled tree peak (GiB) | 10.343 | 6.766 | −34.58% |
| 1,185 | DiT physical peak (GiB) | 10.307 | 6.721 | −34.79% |

Wall time fell 10.80% and 10.53% at 1,100 and 1,185 tokens.
Sampled tree peaks fell 34.90% and 34.58%. Both lengths improved
wall and DiT time in all three interleaved blocks with median
gains above both arm spreads. Sampling can miss brief peaks.
All 24 timed edits matched the pinned tensors and PNGs.

Median host prefetch wait grew by 0.613 and 0.644 s. These waits
can overlap GPU execution and are included in DiT time. Separate
1,185-token profiles attributed 592.230 of 668.966 ms on A and
1,290.403 of 1,374.013 ms on B to step one. Wait spread is diagnostic.

The 1,100-token teapot and 1,185-token lettering edits used seeds
42 and 777 respectively, one gallery teapot, warm vision and VAE
caches and FP32 decoding. Each timed edit read 85,658,962,496 logical weight bytes with
retained scales. Of 1,208 MPSGraph Q4 calls, 1,200 moved to
NAX and eight stayed on MPSGraph.

[Contract and controls](../kernel-agent/contract-short-lazy-nax.md) ·
[Timings and exclusions](../benchmarks/results/m5-max-36gb-short-lazy-nax-v1.json)

## Two-block submission on longer lazy NAX edits

With `--no-modulation-cache`, H3 W4S64 performance edits now
pipeline two DiT blocks at 1,186–1,280 combined text and vision
tokens. This requires M5 Max 36 GiB, one 32×32 reference grid,
1024² output, MPSGraph linears, prefetch and zero weight cache
budget. The first step produces tables on demand. All six steps
keep gathered modulation. Failed writes and unavailable caches
keep individual submissions in this range.

| Tokens | Metric | A depth one | B depth two | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 29.505 | 27.203 | −7.80% |
| 1,186 | DiT (s) | 24.242 | 21.932 | −9.53% |
| 1,186 | Sampled tree peak (GiB) | 5.786 | 6.778 | +17.15% |
| 1,186 | DiT physical peak (GiB) | 5.753 | 6.728 | +16.94% |
| 1,280 | Full edit (s) | 30.001 | 27.660 | −7.80% |
| 1,280 | DiT (s) | 24.636 | 22.294 | −9.51% |
| 1,280 | Sampled tree peak (GiB) | 5.823 | 6.857 | +17.77% |
| 1,280 | DiT physical peak (GiB) | 5.808 | 6.809 | +17.24% |

At 1,186 and 1,280 tokens, wall time fell 7.80% and 7.80%.
Sampled tree peaks rose by 0.992 and 1.035 GiB. All six
interleaved blocks improved wall and DiT time. Gains exceeded
the larger arm spread at both lengths. Both physical peaks
passed the same three limits that ruled out depth two with
MPSGraph Q4. Tree sampling can miss brief peaks.

Each physical peak must stay at or below 9.75 GiB, 105% of B
at 1,185 tokens and 130% of A at the same length.

| Tokens | B tree (GiB) | B DiT (GiB) | Tree vs short | DiT vs short |
| ---: | ---: | ---: | ---: | ---: |
| 1,185 | 6.781 | 6.760 | — | — |
| 1,186 | 6.778 | 6.728 | −0.04% | −0.48% |
| 1,280 | 6.857 | 6.809 | +1.13% | +0.72% |

The two lettering prompts used seed 777, the gallery teapot,
warm vision and VAE caches and FP32 decoding. All 36 timed
edits matched pinned outputs. Both builds used 1,200 FP32-scale NAX and eight MPSGraph Q4
calls, retained scales and 85,658,962,496 logical weight bytes
per timed edit. At 1,185 tokens both arms kept depth two. This
control supplies the short reference for memory.

[Contract and controls](../kernel-agent/contract-lazy-nax-depth.md) ·
[Timings and exclusions](../benchmarks/results/m5-max-36gb-lazy-nax-depth-v1.json)

## AdaLN prefetch order on lazy reference edits

With explicit `--no-modulation-cache`, the first sampling step
computes AdaLN tables on demand. On H3 W4S64, M5 Max 36 GiB,
performance priority, 1024² output and one 32×32 reference grid,
the two readers normally receive the next block's projections
before the table two layers ahead. We tried reversing those
requests for AdaLN weights 2–49. Both builds used two blocks
in flight. The initial pair, final table and later steps kept
the same order.

| Tokens | Metric | A projections first | B AdaLN first | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,100 | Full edit (s) | 26.579 | 26.607 | +0.105% | 0.249% / 0.548% |
| 1,100 | DiT (s) | 21.470 | 21.482 | +0.059% | 0.078% / 0.227% |
| 1,185 | Full edit (s) | 27.179 | 27.149 | −0.110% | 0.181% / 0.076% |
| 1,185 | DiT (s) | 21.912 | 21.924 | +0.052% | 0.156% / 0.046% |
| 1,186 | Full edit (s) | 27.169 | 27.122 | −0.172% | 0.099% / 0.169% |
| 1,186 | DiT (s) | 21.947 | 21.902 | −0.205% | 0.146% / 0.011% |
| 1,280 | Full edit (s) | 27.645 | 27.602 | −0.157% | 0.343% / 0.186% |
| 1,280 | DiT (s) | 22.355 | 22.293 | −0.277% | 0.250% / 0.204% |

Each length used fresh unprofiled processes, matched warmups,
then ABBA, BAAB, ABBA. Values are medians of three block
medians. Spread is max/min minus one per arm. A separate
series at 1,186 tokens enabled the [per-tensor counters](NATIVE_TUNING.md)
to measure the first step.

| First step at 1,186 tokens | A (ms) | B (ms) |
| --- | ---: | ---: |
| All tensors | 1197.170 | 1171.578 |
| AdaLN weights (0–49) | 1196.877 | 1150.489 |
| AdaLN weights (2–49) | 1196.876 | 1150.489 |
| QKV, output, FC1, FC2 weights | 0.017 | 18.554 |
| QKV weights | 0.006 | 1.143 |
| FC1 weights | 0.004 | 15.694 |

In the first step, queuing AdaLN earlier cut the median wait
for the 48 moved weights by 46.4 ms. Projection waits rose
from 0.017 to 18.554 ms, including 15.694 ms at FC1 in B.
The first step saved 25.6 ms of host wait overall. These
medians are computed independently and can overlap GPU work.
The profiled transformer payload peak fell from 2,711,687,744
to 2,552,718,912 bytes in all six samples per arm. This
counter excludes activations and allocator overhead.

Only 1,186 tokens passed both timing gates. Its wall gain
of 0.172% barely exceeded the larger spread of 0.169%.
At 1,100 tokens both medians rose. At 1,185 tokens DiT rose
and the wall gain fell inside the spread. At 1,280 tokens
prefetch wait fell by 7.24% but only two of three blocks
improved wall and DiT. Both physical peaks passed the 1%
growth limit at every length. Keep the existing queue order.

[Contract, controls and default-path costs](../kernel-agent/contract-lazy-adaln-order.md) ·
[Timings, per-layer waits and exclusions](../benchmarks/results/m5-max-36gb-lazy-adaln-order-v1.json)

## NAX with individual submissions on lazy edits

This experiment introduced FP32-scale NAX for eligible H3 W4S64
projections with one 32×32 reference grid at 1,281–1,536 combined
text and vision tokens with explicit `--no-modulation-cache`.
This requires M5 Max 36 GiB, 1024² output, MPSGraph linears,
performance priority, prefetch and zero weight cache budget. Both
builds in this comparison used individual submissions (depth zero),
lazy first-step tables and gathered modulation. The [next experiment](#one-submission-per-block-on-long-lazy-nax-edits)
changed submission depth. Both builds kept MPSGraph Q4 on cache
hits, successful saves, unavailable caches and failed writes.
A [later comparison](#nax-on-long-single-reference-cache-hits) extended NAX to cache hits.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 37.402 | 35.695 | −4.57% |
| 1,281 | DiT (s) | 32.109 | 30.388 | −5.36% |
| 1,281 | Sampled tree peak (GiB) | 7.700 | 5.508 | −28.47% |
| 1,281 | DiT physical peak (GiB) | 7.731 | 5.562 | −28.06% |
| 1,408 | Full edit (s) | 38.384 | 36.767 | −4.21% |
| 1,408 | DiT (s) | 32.891 | 31.294 | −4.85% |
| 1,408 | Sampled tree peak (GiB) | 7.754 | 5.612 | −27.63% |
| 1,408 | DiT physical peak (GiB) | 7.806 | 5.604 | −28.21% |
| 1,536 | Full edit (s) | 39.755 | 38.093 | −4.18% |
| 1,536 | DiT (s) | 34.121 | 32.489 | −4.78% |
| 1,536 | Sampled tree peak (GiB) | 7.866 | 5.708 | −27.44% |
| 1,536 | DiT physical peak (GiB) | 7.867 | 5.710 | −27.42% |

All nine blocks improved both wall time and DiT time. Wall
time fell 4.18–4.57% and sampled process-tree peaks fell
27.44–28.47%. Tree sampling can miss brief peaks. The 1,281-token
edit spent more time waiting for prefetch (2.7 to 55.4 ms).
Wait varied across blocks and can overlap GPU work.

A used 1,208 MPSGraph Q4 calls. B used 1,200 FP32-scale NAX
and eight MPSGraph Q4 calls. Both read 85,658,962,496 logical
weight bytes per timed edit. All 36 timed edits matched the
incumbent conditioning, embeddings, noise, latent and PNG hashes.
These results measure the Q4 change at fixed depth. Shorter
edits through 1,280 tokens still pipeline two blocks.

The three lettering prompts used the gallery teapot, seed 777,
warm private vision and VAE caches, six dense PDD evaluations
and FP32 decoding. Each edit ran in a fresh unprofiled process.
Wall time includes launch, tensor hashing and exit. After matched
warmups at each length, we rotated ABBA, BAAB, ABBA. Values
are medians of three block medians. Spread is max/min minus one
within each arm. Results cover three requests on one machine.

[Contract and projection checks](../kernel-agent/contract-lazy-individual-nax.md) ·
[Prompts, hashes and timings](../benchmarks/results/m5-max-36gb-lazy-individual-nax-v1.json)

## One submission per block on long lazy NAX edits

For H3 W4S64 performance edits with explicit `--no-modulation-cache`
and 1,281–1,536 combined text and vision tokens, this experiment
batched each block and waited for it to complete. The [next
experiment](#two-blocks-in-flight-on-long-lazy-nax-edits) increased the depth to two.
Both builds in this comparison used M5 Max 36 GiB, 1024² output,
one 32×32 reference grid, prefetch, zero weight cache budget,
MPSGraph linears, FP32-scale NAX, first-step table production and
gathered modulation.

| Tokens | Metric | A individual | B one block | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 36.022 | 30.300 | −15.88% |
| 1,281 | DiT (s) | 30.676 | 24.944 | −18.69% |
| 1,281 | Sampled tree peak (GiB) | 5.511 | 5.855 | +6.23% |
| 1,281 | DiT physical peak (GiB) | 5.539 | 5.812 | +4.92% |
| 1,408 | Full edit (s) | 37.006 | 30.966 | −16.32% |
| 1,408 | DiT (s) | 31.457 | 25.444 | −19.11% |
| 1,408 | Sampled tree peak (GiB) | 5.570 | 5.865 | +5.29% |
| 1,408 | DiT physical peak (GiB) | 5.622 | 5.877 | +4.55% |
| 1,536 | Full edit (s) | 38.244 | 31.916 | −16.55% |
| 1,536 | DiT (s) | 32.614 | 26.238 | −19.55% |
| 1,536 | Sampled tree peak (GiB) | 5.680 | 6.003 | +5.69% |
| 1,536 | DiT physical peak (GiB) | 5.703 | 5.977 | +4.81% |

Wall time fell 15.88–16.55% and DiT time fell 18.69–19.55%.
Every interleaved block improved both times. At each length,
median savings exceeded the spread in either arm. Sampled
process-tree peaks rose by 0.295–0.344 GiB (5.29–6.23%).
Tree sampling can miss brief peaks. Prefetch wait rose from
2–21 ms to 854–1,105 ms. This host wait can overlap GPU work
and is included in DiT time.

Both median physical peaks stayed below 9.75 GiB, 105% of B
at 1,280 tokens and 130% of A at the same length. The 1,280-token
control used two blocks in flight in both builds.

| Tokens | B tree (GiB) | B DiT (GiB) | Tree vs 1,280 | DiT vs 1,280 |
| ---: | ---: | ---: | ---: | ---: |
| 1,280 | 6.856 | 6.802 | — | — |
| 1,281 | 5.855 | 5.812 | −14.61% | −14.56% |
| 1,408 | 5.865 | 5.877 | −14.46% | −13.60% |
| 1,536 | 6.003 | 5.977 | −12.44% | −12.13% |

All 48 timed edits matched the pinned conditioning, embeddings,
noise, latent and PNG hashes. Both builds made 1,200 FP32-scale
NAX and eight MPSGraph Q4 calls per timed edit and read
85,658,962,496 logical weight bytes. The four lettering prompts
used the gallery teapot, seed 777, warm private vision and VAE
caches, six dense PDD evaluations and FP32 decoding.

Each edit ran in a fresh unprofiled process including launch,
tensor hashing and exit. After matched warmups, the order at
each length was ABBA, BAAB, ABBA. Values are medians of the
three block medians. Spread is max/min minus one within each
arm. Results cover these requests on one device.

[Contract, probes and controls](../kernel-agent/contract-lazy-long-block.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-lazy-long-block-v1.json)

## Two blocks in flight on long lazy NAX edits

H3 W4S64 performance edits with explicit `--no-modulation-cache`
now allow two DiT blocks in flight at 1,281–1,536 combined text
and vision tokens. The runtime submits one batch per block and
waits for outstanding work before the final layer of each step.
This requires M5 Max 36 GiB, 1024² output, one 32×32 reference
grid, prefetch, zero weight cache budget and MPSGraph linears.
Both builds use FP32-scale NAX, produce tables during the first
step and gather modulation rows. At these lengths, successful
saves, cache hits and write failures keep individual submissions.

| Tokens | Metric | A depth one | B depth two | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 30.265 | 27.916 | −7.76% |
| 1,281 | DiT (s) | 24.937 | 22.553 | −9.56% |
| 1,281 | Sampled tree peak (GiB) | 5.814 | 6.861 | +18.01% |
| 1,281 | DiT physical peak (GiB) | 5.809 | 6.831 | +17.59% |
| 1,408 | Full edit (s) | 30.930 | 28.531 | −7.76% |
| 1,408 | DiT (s) | 25.462 | 23.031 | −9.55% |
| 1,408 | Sampled tree peak (GiB) | 5.890 | 6.968 | +18.30% |
| 1,408 | DiT physical peak (GiB) | 5.891 | 6.938 | +17.76% |
| 1,536 | Full edit (s) | 31.818 | 29.397 | −7.61% |
| 1,536 | DiT (s) | 26.204 | 23.765 | −9.31% |
| 1,536 | Sampled tree peak (GiB) | 6.020 | 7.086 | +17.70% |
| 1,536 | DiT physical peak (GiB) | 5.971 | 7.066 | +18.33% |

All nine interleaved blocks improved wall and DiT times.
Wall time fell 7.61–7.76% and DiT time fell 9.31–9.56%.
At each length, these gains exceeded the spread in either arm.
Sampled process-tree peaks rose by 1.047–1.078 GiB (17.70–18.30%).
Sampling can miss brief peaks. Host prefetch wait increased by
9–39 ms and can overlap GPU work.

At each changed length both median physical peaks stayed below
9.75 GiB, 105% of B at 1,280 tokens and 130% of A at the same
length. The 1,280-token control used depth two in both builds.
At 1,536 tokens the DiT peak was 3.79% above this control.

| Tokens | B tree (GiB) | B DiT (GiB) | Tree vs 1,280 | DiT vs 1,280 |
| ---: | ---: | ---: | ---: | ---: |
| 1,280 | 6.861 | 6.808 | — | — |
| 1,281 | 6.861 | 6.831 | +0.01% | +0.34% |
| 1,408 | 6.968 | 6.938 | +1.56% | +1.91% |
| 1,536 | 7.086 | 7.066 | +3.28% | +3.79% |

All 48 timed edits matched the pinned conditioning, embeddings,
noise, latent and PNG hashes. Both builds made 1,200 FP32-scale
NAX and eight MPSGraph Q4 calls per timed edit and read
85,658,962,496 logical weight bytes. The four lettering prompts
used the gallery teapot, seed 777, warm private vision and VAE
caches, six dense PDD evaluations and FP32 decoding.

Each edit ran in a fresh unprofiled process including launch,
tensor hashing and exit. After matched warmups, the order at
each length was ABBA, BAAB, ABBA. Values are medians of the
three block medians. Spread is max/min minus one within each
arm. Results cover these requests on one device.

[Contract, probes and controls](../kernel-agent/contract-lazy-long-pipeline.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-lazy-long-pipeline-v1.json)

## NAX on long single-reference cache hits

H3 W4S64 performance edits now use FP32-scale NAX on modulation
cache hits at 1,281–1,536 combined text and vision tokens with
one 32×32 reference grid. This requires M5 Max 36 GiB, 1024²
output, MPSGraph linears, prefetch and a zero weight cache budget.
Both builds in this experiment gathered modulation and used
individual submissions (depth zero). A [later comparison](#indexed-modulation-on-long-single-reference-cache-hits)
changed hits to indexed modulation. Both builds used MPSGraph Q4
on successful saves and failed writes. A [separate comparison](#nax-on-long-single-reference-cache-fills)
extended NAX to successful saves. Explicitly disabled caching keeps NAX
with two blocks in flight.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 35.751 | 34.064 | −4.72% |
| 1,281 | DiT (s) | 30.653 | 28.998 | −5.40% |
| 1,281 | Sampled tree peak (GiB) | 7.366 | 5.206 | −29.33% |
| 1,281 | DiT physical peak (GiB) | 7.361 | 5.237 | −28.85% |
| 1,408 | Full edit (s) | 36.671 | 35.105 | −4.27% |
| 1,408 | DiT (s) | 31.387 | 29.834 | −4.95% |
| 1,408 | Sampled tree peak (GiB) | 7.423 | 5.309 | −28.47% |
| 1,408 | DiT physical peak (GiB) | 7.426 | 5.289 | −28.78% |
| 1,536 | Full edit (s) | 38.017 | 36.393 | −4.27% |
| 1,536 | DiT (s) | 32.585 | 30.947 | −5.03% |
| 1,536 | Sampled tree peak (GiB) | 7.514 | 5.344 | −28.88% |
| 1,536 | DiT physical peak (GiB) | 7.510 | 5.389 | −28.24% |

All nine interleaved blocks improved wall and DiT time. At each
length the median gains exceeded the timing spread of both builds.
Full edits took 1.57–1.69 s less (4.27–4.72%) and DiT time fell
4.95–5.40%. Sampled process-tree peaks fell by 2.11–2.17 GiB
(28.47–29.33%). Sampling can miss brief peaks. Median host
prefetch wait increased by 0.008–0.054 ms and stayed below
0.56 ms in both builds.

A issued 1,208 MPSGraph Q4 calls. B issued 1,200 FP32-scale NAX
and eight MPSGraph Q4 calls. Each timed hit read 59,516,883,008
logical weight bytes. All 36 edits matched the pinned conditioning,
embedding, noise, latent and PNG hashes. Each cache file kept its
checksum, inode, size and modification time.

The three lettering prompts used the gallery teapot, seed 777,
warm private vision, VAE and modulation caches, six dense PDD
evaluations and FP32 decoding. Each edit ran in a fresh unprofiled
process including launch, tensor hashing and exit. After matched
warmups at each length, the order was ABBA, BAAB, ABBA. Values
are medians of three block medians. Spread is max/min minus one
within each arm. These results cover three requests on one device.

[Contract, probes and controls](../kernel-agent/contract-long-hit-q4.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-hit-q4-v1.json)

## Indexed modulation on long single-reference cache hits

H3 W4S64 performance edits now index the compact modulation
table in both RMS norms and both gated residuals on cache hits
at 1,281–1,536 combined text and vision tokens. This requires
M5 Max 36 GiB, 1024² output, one 32×32 reference grid, MPSGraph
linears, prefetch and a zero weight cache budget. Both builds
in this comparison used FP32-scale NAX and individual submissions.
A [later experiment](#two-blocks-in-flight-on-long-indexed-cache-hits) increased
the depth to two on hits. Both builds used MPSGraph Q4 with
gathered modulation for successful saves and failed writes.
Explicitly disabled caching keeps gathered NAX at depth two.

| Tokens | Metric | A gathered | B indexed | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 34.441 | 32.918 | −4.42% |
| 1,281 | DiT (s) | 29.295 | 27.785 | −5.15% |
| 1,281 | Sampled tree peak (GiB) | 5.228 | 5.006 | −4.25% |
| 1,281 | DiT physical peak (GiB) | 5.300 | 5.039 | −4.91% |
| 1,408 | Full edit (s) | 35.552 | 33.989 | −4.40% |
| 1,408 | DiT (s) | 30.143 | 28.645 | −4.97% |
| 1,408 | Sampled tree peak (GiB) | 5.266 | 5.054 | −4.01% |
| 1,408 | DiT physical peak (GiB) | 5.289 | 5.111 | −3.36% |
| 1,536 | Full edit (s) | 36.708 | 35.149 | −4.25% |
| 1,536 | DiT (s) | 31.171 | 29.649 | −4.88% |
| 1,536 | Sampled tree peak (GiB) | 5.325 | 5.102 | −4.20% |
| 1,536 | DiT physical peak (GiB) | 5.353 | 5.130 | −4.17% |

Wall time fell by 1.52–1.56 s (4.25–4.42%) and DiT time by
4.88–5.15%. All nine interleaved blocks improved both times.
At every length the median gains exceeded the timing spread of
both builds. Sampled process-tree peaks fell by 216–229 MiB
(4.01–4.25%). Sampling can miss brief peaks. Median host prefetch
wait rose by 0.038–0.067 ms and stayed below 0.62 ms.

All 36 timed edits matched the pinned conditioning, embedding,
noise, latent and PNG hashes. Each hit kept the cache file's
checksum, inode, size and modification time. Both builds used
1,200 FP32-scale NAX and eight MPSGraph Q4 calls per edit and
read 59,516,883,008 logical weight bytes.

The three lettering prompts used the gallery teapot, seed 777,
warm private vision, VAE and modulation caches, six dense PDD
evaluations and FP32 decoding. Each edit ran in a fresh unprofiled
process including launch, tensor hashing and exit. After matched
warmups at each length, the order was ABBA, BAAB, ABBA. Values
are medians of three block medians. Spread is max/min minus one
within each arm. These results cover three requests on one device.

[Contract, probes and controls](../kernel-agent/contract-long-hit-indexed.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-hit-indexed-v1.json)

## Two blocks in flight on long indexed cache hits

H3 W4S64 performance edits now keep two DiT blocks in flight
on modulation cache hits at 1,281–1,536 combined text and vision
tokens. This requires M5 Max 36 GiB, 1024² output, one 32×32
reference grid, MPSGraph linears, prefetch and zero weight cache
budget. The runtime submits one batch per block and drains the
queue before the final layer of each step. Both builds used
individual MPSGraph Q4 submissions on saves and failed writes.
A [later experiment](#nax-on-long-single-reference-cache-fills) changed
successful saves to NAX. Explicitly disabled caching keeps
gathered NAX at depth two.

| Tokens | Metric | A individual | B depth two | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 33.128 | 25.583 | −22.78% |
| 1,281 | DiT (s) | 27.979 | 20.415 | −27.04% |
| 1,281 | Sampled tree peak (GiB) | 5.016 | 6.374 | +27.07% |
| 1,281 | DiT physical peak (GiB) | 5.022 | 6.354 | +26.53% |
| 1,408 | Full edit (s) | 34.099 | 26.320 | −22.81% |
| 1,408 | DiT (s) | 28.762 | 20.970 | −27.09% |
| 1,408 | Sampled tree peak (GiB) | 5.067 | 6.449 | +27.28% |
| 1,408 | DiT physical peak (GiB) | 5.061 | 6.426 | +26.98% |
| 1,536 | Full edit (s) | 35.296 | 27.314 | −22.62% |
| 1,536 | DiT (s) | 29.806 | 21.824 | −26.78% |
| 1,536 | Sampled tree peak (GiB) | 5.109 | 6.550 | +28.20% |
| 1,536 | DiT physical peak (GiB) | 5.128 | 6.519 | +27.11% |

All nine interleaved blocks improved wall and DiT times.
Full edits took 7.55–7.98 s less (22.62–22.81%) and DiT time
fell 26.78–27.09%. At every length the median gains exceeded
both timing spreads. Host prefetch wait rose from 0.51–0.60 ms
to 50–52 ms. This wait can overlap GPU work and is included in
DiT time.

Sampled process-tree peaks rose by 1.36–1.44 GiB (27.07–28.20%)
and DiT physical peaks rose by 26.53–27.11%. Sampling can miss
brief peaks. Both median peaks stayed below 6.75 GiB and 105%
of the corresponding B median at 1,280 tokens. This control
used two blocks in flight on both builds.

| Tokens | B tree (GiB) | B DiT (GiB) | Tree vs 1,280 | DiT vs 1,280 |
| ---: | ---: | ---: | ---: | ---: |
| 1,280 | 6.356 | 6.337 | — | — |
| 1,281 | 6.374 | 6.354 | +0.30% | +0.27% |
| 1,408 | 6.449 | 6.426 | +1.47% | +1.40% |
| 1,536 | 6.550 | 6.519 | +3.06% | +2.86% |

All 48 timed edits matched the pinned conditioning, embedding,
noise, latent and PNG hashes. Each hit preserved the table file's
checksum, inode, size and modification time. Both builds used
indexed modulation, 1,200 FP32-scale NAX and eight MPSGraph Q4
calls per edit and read 59,516,883,008 logical weight bytes.

The four lettering prompts used the gallery teapot, seed 777,
warm private vision, VAE and modulation caches, six dense PDD
evaluations and FP32 decoding. Each edit ran in a fresh unprofiled
process including launch, tensor hashing and exit. After matched
warmups at each length, the order was ABBA, BAAB, ABBA. Values
are medians of three block medians. Spread is max/min minus one
within each arm. Results cover these requests on one device.

[Contract, probes and controls](../kernel-agent/contract-long-hit-depth.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-hit-depth-v1.json)

## NAX on long single-reference cache fills

H3 W4S64 performance edits now use FP32-scale NAX for eligible
projections after saving a new modulation table at 1,281–1,536
combined text and vision tokens. This requires M5 Max 36 GiB,
1024² output, one 32×32 reference grid, MPSGraph linears,
prefetch and zero weight cache budget. Both builds used gathered
modulation and individual submissions on saves. A [later comparison](#two-blocks-in-flight-on-long-single-reference-cache-fills)
extended depth two to saves. Cache hits keep indexed
modulation at depth two. Failed writes keep MPSGraph Q4.
Explicitly disabled caching keeps gathered NAX at depth two.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 39.965 | 38.487 | −3.70% |
| 1,281 | DiT (s) | 34.795 | 33.333 | −4.20% |
| 1,281 | Sampled tree peak (GiB) | 7.469 | 5.340 | −28.51% |
| 1,281 | DiT physical peak (GiB) | 7.440 | 5.349 | −28.10% |
| 1,408 | Full edit (s) | 40.944 | 39.494 | −3.54% |
| 1,408 | DiT (s) | 35.573 | 34.140 | −4.03% |
| 1,408 | Sampled tree peak (GiB) | 7.545 | 5.370 | −28.82% |
| 1,408 | DiT physical peak (GiB) | 7.532 | 5.376 | −28.62% |
| 1,536 | Full edit (s) | 42.245 | 40.894 | −3.20% |
| 1,536 | DiT (s) | 36.759 | 35.377 | −3.76% |
| 1,536 | Sampled tree peak (GiB) | 7.571 | 5.395 | −28.73% |
| 1,536 | DiT physical peak (GiB) | 7.586 | 5.405 | −28.75% |

All nine interleaved blocks improved wall and DiT times. At each
length the median gains exceeded the timing spread of both builds.
Full edits took 1.35–1.48 s less (3.20–3.70%) and DiT time fell
3.76–4.20%. Sampled process-tree peaks fell by 2.13–2.18 GiB
(28.51–28.82%). Sampling can miss brief peaks. Host prefetch
wait remained around 3.15 s. It rose by 14 and 19 ms at the
first two lengths and fell by 3 ms at 1,536 tokens.

A issued 1,208 MPSGraph Q4 calls. B issued 1,200 FP32-scale NAX
and eight MPSGraph Q4 calls. Each timed fill read 85,658,962,496
logical weight bytes. All 36 matched the pinned conditioning,
embedding, noise, latent, PNG and modulation table payload hashes.
All 36 files reopened as indexed hits at depth two. Each reopen
preserved the checksum, inode, size and modification time and
reproduced the original latent and PNG.

The three lettering prompts used the gallery teapot, seed 777,
warm private vision and VAE caches, six dense PDD evaluations
and FP32 decoding. Every fill used a new empty modulation cache
directory and a fresh unprofiled process. Wall time includes
launch, tensor hashing, the save and exit. File integrity checks
and reopens ran separately. After matched warmups at each length,
the order was ABBA, BAAB, ABBA. Values are medians of three
block medians. Spread is max/min minus one within each arm.
These results cover three requests on one device.

[Contract, probes and controls](../kernel-agent/contract-long-fill-q4.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-fill-q4-v1.json)

## Two blocks in flight on long single-reference cache fills

H3 W4S64 performance edits now keep two DiT blocks in flight
after a successful modulation save at 1,281–1,536 combined
text and vision tokens. This requires M5 Max 36 GiB, 1024²
output, one 32×32 reference grid, MPSGraph linears, prefetch
and zero weight cache budget. The existing queue submits one
batch per block and drains before the final layer of each step.
Saves keep gathered modulation. Hits keep indexed modulation
at depth two. Failed writes keep individual MPSGraph Q4
submissions. Explicitly disabled caching keeps gathered NAX
at depth two.

We measured fresh unprofiled edits with the gallery teapot, lettering
prompts, seed 777, six dense PDD evaluations and FP32 VAE. Vision
and VAE caches were warm and private to each build. Each edit
started a new process with an empty modulation directory. Wall
time includes launch, tensor hashing, the save and exit. File
verification, reopens and weight profiles ran separately.

At 1,280 tokens both builds used depth two as a memory control.
At 1,281, 1,408 and 1,536 tokens A used individual submissions and
B kept two blocks in flight. After matched warmups at each length
the order was ABBA, BAAB, ABBA. We compare medians of three block
medians. Spread is max/min minus one within each arm.

| Tokens | Metric | A | B depth two | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,280 | Full edit (s) | 29.075 | 29.035 | −0.14% |
| 1,280 | DiT (s) | 23.951 | 23.930 | −0.09% |
| 1,280 | Sampled tree peak (GiB) | 6.929 | 6.928 | −0.01% |
| 1,280 | DiT physical peak (GiB) | 6.878 | 6.895 | +0.25% |
| 1,281 | Full edit (s) | 38.722 | 29.470 | −23.89% |
| 1,281 | DiT (s) | 33.490 | 24.227 | −27.66% |
| 1,281 | Sampled tree peak (GiB) | 5.296 | 6.926 | +30.78% |
| 1,281 | DiT physical peak (GiB) | 5.270 | 6.900 | +30.92% |
| 1,408 | Full edit (s) | 39.734 | 30.269 | −23.82% |
| 1,408 | DiT (s) | 34.321 | 24.840 | −27.62% |
| 1,408 | Sampled tree peak (GiB) | 5.358 | 7.027 | +31.14% |
| 1,408 | DiT physical peak (GiB) | 5.356 | 6.972 | +30.17% |
| 1,536 | Full edit (s) | 40.846 | 31.264 | −23.46% |
| 1,536 | DiT (s) | 35.293 | 25.672 | −27.26% |
| 1,536 | Sampled tree peak (GiB) | 5.422 | 7.144 | +31.78% |
| 1,536 | DiT physical peak (GiB) | 5.423 | 7.118 | +31.26% |

Across the three changed lengths, wall time fell 9.25–9.58 s
(23.46–23.89%) and DiT time fell 27.26–27.66%. Both improved in
all nine interleaved blocks. Each median gain exceeded the timing
spread of both builds. Host prefetch wait increased 43–53 ms.

The sampled process-tree peak rose 1.63–1.72 GiB (30.78–31.78%).
The highest B medians were 7.144 GiB for the tree and 7.118 GiB
for DiT. Both were below 7.25 GiB and 105% of the corresponding
1,280-token B median (6.928 GiB for the tree and 6.895 GiB for
DiT). These limits apply to medians. One of the six timed B
saves at 1,536 tokens reached 7.255 GiB in the sampled tree.
That sample is included. Sampling can miss brief peaks. The
low-memory policy is unchanged.

All 48 timed saves matched the pinned conditioning, embedding,
noise, latent, PNG and table payload hashes. Each read
85,658,962,496 logical weight bytes and issued 1,200 FP32-scale
NAX and eight MPSGraph Q4 calls. These results cover the tested
prompts on one device.

[Contract, probes and controls](../kernel-agent/contract-long-fill-depth.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-fill-depth-v1.json)

## Serial projection buffers on long low-memory cache fills

On M5 Max 36 GiB, H3 W4S64 low-memory edits now reuse the
existing weight and scale buffers after a successful modulation
save at 1,281–1,536 combined text and vision tokens. This requires
1024² output, one 32×32 reference grid, blocking MPSGraph linears,
no prefetch and zero weight cache budget. Both builds gathered
modulation rows and retained scales on hits. Later experiments
extended [buffer reuse to hits](#serial-projection-buffers-on-long-low-memory-cache-hits)
and [direct indexing to saves](#indexed-modulation-on-long-low-memory-cache-fills).
Both builds retained scales with caching disabled and after failed
saves. [A later study](#serial-buffers-for-long-edits-with-modulation-caching-disabled) extended reuse to explicitly
disabled caching. Failed writes and performance priority are unchanged.

We compared retained main scales (A) with serial buffer reuse (B).
Both builds used the gallery teapot, lettering prompts, seed 777,
six dense PDD evaluations and FP32 VAE. Low-memory mode bypassed
the vision and reference VAE caches. Each edit started a fresh
unprofiled process with an empty modulation directory. Wall time
includes launch, tensor hashing, the save and exit. File checks,
reopens and weight profiles ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

| Tokens | Metric | A retained scales | B serial buffers | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 50.128 | 47.506 | −5.23% |
| 1,281 | DiT (s) | 40.716 | 38.171 | −6.25% |
| 1,281 | Sampled tree peak (GiB) | 7.414 | 6.173 | −16.74% |
| 1,281 | DiT physical peak (GiB) | 7.457 | 6.163 | −17.35% |
| 1,408 | Full edit (s) | 51.191 | 48.529 | −5.20% |
| 1,408 | DiT (s) | 41.480 | 38.873 | −6.28% |
| 1,408 | Sampled tree peak (GiB) | 7.464 | 6.239 | −16.42% |
| 1,408 | DiT physical peak (GiB) | 7.488 | 6.261 | −16.39% |
| 1,536 | Full edit (s) | 52.438 | 49.860 | −4.92% |
| 1,536 | DiT (s) | 42.525 | 39.912 | −6.14% |
| 1,536 | Sampled tree peak (GiB) | 7.536 | 6.298 | −16.43% |
| 1,536 | DiT physical peak (GiB) | 7.546 | 6.361 | −15.71% |

DiT physical peaks fell 1.19–1.29 GiB (15.71–17.35%) and sampled
process-tree peaks fell 1.23–1.24 GiB (16.42–16.74%). Full edits
took 2.58–2.66 s less (4.92–5.23%) and DiT time fell 6.14–6.28%.
All four metrics improved in all nine interleaved blocks. Each
median reduction exceeded the corresponding spread of both builds.

All 36 timed saves matched the pinned conditioning, embedding,
noise, latent, PNG and table payload hashes. Each issued 1,208
MPSGraph Q4 calls with individual submissions and gathered
modulation. Logical weight reads rose from 85,658,962,496 to
91,680,082,496 bytes per fill. Reusing the scale buffer means
rereading 6,021,120,000 bytes across the five later passes.
Physical storage traffic depends on the OS file cache.
Sampling can miss short peaks. These results cover three
requests on one device.

[Contract, probes and controls](../kernel-agent/contract-long-save-serial.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-save-serial-v1.json)

## Serial projection buffers on long low-memory cache hits

On M5 Max 36 GiB, H3 W4S64 low-memory edits now reuse the
serial weight and scale buffers on modulation cache hits at
1,281–1,536 combined text and vision tokens. This requires
1024² output, one 32×32 reference grid, blocking MPSGraph
linears, no prefetch and zero weight cache budget. Both builds
gathered modulation rows on hits and successful saves at these
lengths. A [later experiment](#indexed-modulation-on-long-low-memory-cache-hits) changed hits to direct indexing.
Both builds retained scales with caching disabled and after
failed writes. Performance priority is unchanged.

We compared retained main scales (A) with serial buffer reuse (B).
Both builds used the gallery teapot, lettering prompts, seed 777,
six dense PDD evaluations and FP32 VAE. Low-memory mode bypassed
the vision and reference VAE caches. We primed one private
modulation table per build and verified its integrity before and
after each hit. Each edit started a fresh unprofiled process.
Wall time includes launch, tensor hashing, the cache hit and exit.
Priming, file checks and weight profiles ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

| Tokens | Metric | A retained scales | B serial buffers | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 44.704 | 42.300 | −5.38% |
| 1,281 | DiT (s) | 35.446 | 33.062 | −6.73% |
| 1,281 | Sampled tree peak (GiB) | 7.322 | 6.106 | −16.60% |
| 1,281 | DiT physical peak (GiB) | 7.381 | 6.160 | −16.54% |
| 1,408 | Full edit (s) | 45.439 | 43.110 | −5.12% |
| 1,408 | DiT (s) | 35.993 | 33.597 | −6.66% |
| 1,408 | Sampled tree peak (GiB) | 7.377 | 6.168 | −16.40% |
| 1,408 | DiT physical peak (GiB) | 7.418 | 6.140 | −17.23% |
| 1,536 | Full edit (s) | 46.860 | 44.421 | −5.20% |
| 1,536 | DiT (s) | 37.162 | 34.743 | −6.51% |
| 1,536 | Sampled tree peak (GiB) | 7.444 | 6.217 | −16.48% |
| 1,536 | DiT physical peak (GiB) | 7.446 | 6.251 | −16.05% |

DiT physical peaks fell 1.20–1.28 GiB (16.05–17.23%) and sampled
process-tree peaks fell 1.21–1.23 GiB (16.40–16.60%). Full edits
took 2.33–2.44 s less (5.12–5.38%) and DiT time fell 6.51–6.73%.
All four metrics improved in all nine interleaved blocks. Each
median reduction exceeded the corresponding spread of both builds.

All 36 timed hits matched the pinned conditioning, embedding,
noise, latent, PNG and table payload hashes. Each issued 1,208
MPSGraph Q4 calls with individual submissions. Logical weight
reads rose from 59,516,883,008 to 65,538,003,008 bytes per hit.
Reusing the scale buffer means rereading 6,021,120,000 bytes
across the five later passes. Physical storage traffic depends
on the OS file cache. Sampling can miss short peaks. These
results cover three requests on one device.

[Contract, probes and controls](../kernel-agent/contract-long-read-serial.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-read-serial-v1.json)

## Indexed modulation on long low-memory cache hits

On M5 Max 36 GiB, H3 W4S64 low-memory edits now index the
compact modulation table in both norms and gated residuals
on cache hits at 1,281–1,536 combined text and vision tokens.
This requires 1024² output, one 32×32 reference grid, blocking
MPSGraph linears, no prefetch and zero weight cache budget.
Both builds gathered modulation rows on successful saves.
A [subsequent experiment](#indexed-modulation-on-long-low-memory-cache-fills) extended indexing to saves.
Disabled caching, failed writes and performance priority are
unchanged.

We compared gathered rows (A) with direct indexing (B).
Both builds used the gallery teapot, lettering prompts, seed 777,
six dense PDD evaluations and FP32 VAE. Low-memory mode bypassed
the vision and reference VAE caches. We primed one private
modulation table per build and verified its integrity before and
after each hit. Each edit started a fresh unprofiled process.
Wall time includes launch, tensor hashing, the cache hit and exit.
Priming, file checks and weight profiles ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

| Tokens | Metric | A gathered | B indexed | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 41.733 | 40.495 | −2.97% |
| 1,281 | DiT (s) | 32.541 | 31.354 | −3.65% |
| 1,281 | Sampled tree peak (GiB) | 6.102 | 5.903 | −3.27% |
| 1,281 | DiT physical peak (GiB) | 6.156 | 5.844 | −5.06% |
| 1,408 | Full edit (s) | 42.785 | 41.505 | −2.99% |
| 1,408 | DiT (s) | 33.344 | 32.086 | −3.77% |
| 1,408 | Sampled tree peak (GiB) | 6.162 | 5.949 | −3.45% |
| 1,408 | DiT physical peak (GiB) | 6.158 | 5.910 | −4.04% |
| 1,536 | Full edit (s) | 44.086 | 42.757 | −3.02% |
| 1,536 | DiT (s) | 34.416 | 33.120 | −3.77% |
| 1,536 | Sampled tree peak (GiB) | 6.217 | 6.002 | −3.45% |
| 1,536 | DiT physical peak (GiB) | 6.271 | 5.945 | −5.20% |

Full edits took 1.24–1.33 s less (2.97–3.02%) and DiT time fell
3.65–3.77%. Sampled process-tree peaks fell 204–220 MiB
(3.27–3.45%) and DiT physical peaks fell 255–334 MiB (4.04–5.20%).
All four metrics improved in all nine interleaved blocks.
Each median reduction exceeded the corresponding spread of
both builds. Sampling can miss brief peaks.

All 36 timed hits matched the pinned conditioning, embedding,
noise, latent, PNG and table payload hashes. Both builds reused
the serial projection buffers, issued 1,208 MPSGraph Q4 calls
with individual submissions and read 65,538,003,008 logical
weight bytes per hit. Results cover three requests on one device.

[Contract, probes and controls](../kernel-agent/contract-long-read-index.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-read-index-v1.json)

## Indexed modulation on long low-memory cache fills

On M5 Max 36 GiB, H3 W4S64 low-memory edits now index the compact
modulation table in both norms and gated residuals after a successful
save at 1,281–1,536 combined text and vision tokens. This requires
1024² output, one 32×32 reference grid, blocking MPSGraph linears,
no prefetch and zero weight cache budget. Cache hits already used
indexing. Disabled caching, failed writes and performance priority
are unchanged.

We compared gathered rows (A) with direct indexing (B). Both
builds used the gallery teapot, lettering prompts, seed 777,
six dense PDD evaluations and FP32 VAE. Low-memory mode bypassed
the vision and reference VAE caches. Every edit started a fresh
unprofiled process with an empty private modulation directory.
Wall time includes launch, tensor hashing, the save and exit.
File checks, reopens and weight profiles ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

| Tokens | Metric | A gathered | B indexed | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 47.094 | 45.777 | −2.80% |
| 1,281 | DiT (s) | 37.793 | 36.421 | −3.63% |
| 1,281 | Sampled tree peak (GiB) | 6.209 | 5.983 | −3.64% |
| 1,281 | DiT physical peak (GiB) | 6.263 | 5.914 | −5.57% |
| 1,408 | Full edit (s) | 48.253 | 47.128 | −2.33% |
| 1,408 | DiT (s) | 38.658 | 37.241 | −3.66% |
| 1,408 | Sampled tree peak (GiB) | 6.240 | 6.019 | −3.54% |
| 1,408 | DiT physical peak (GiB) | 6.292 | 5.967 | −5.16% |
| 1,536 | Full edit (s) | 49.726 | 48.471 | −2.53% |
| 1,536 | DiT (s) | 39.818 | 38.516 | −3.27% |
| 1,536 | Sampled tree peak (GiB) | 6.310 | 6.072 | −3.76% |
| 1,536 | DiT physical peak (GiB) | 6.339 | 6.029 | −4.89% |

Full edits took 1.12–1.32 s less (2.33–2.80%) and DiT time fell
3.27–3.66%. Sampled process-tree peaks fell 226–243 MiB
(3.54–3.76%) and DiT physical peaks fell 318–357 MiB (4.89–5.57%).
All four metrics improved in all nine interleaved blocks.
Each median reduction exceeded the corresponding spread of
both builds. Sampling can miss brief peaks.

All 36 timed saves matched the pinned conditioning, embedding,
noise, latent, PNG and table payload hashes. Both builds reused
serial projection buffers, issued 1,208 MPSGraph Q4 calls with
individual submissions and read 91,680,082,496 logical weight
bytes per fill. Results cover three requests on one device.

All 36 files reopened as indexed hits in separate processes
with unchanged checksums, inodes, sizes, modification times
and output hashes.

[Contract, probes and controls](../kernel-agent/contract-long-save-index.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-save-index-v1.json)

## Serial buffers for long edits with modulation caching disabled

On M5 Max 36 GiB, H3 W4S64 low-memory edits with
`--no-modulation-cache` now reuse the existing weight and scale
buffers at 1,281–1,536 combined text and vision tokens. This
requires 1024² output, one 32×32 reference grid, blocking
MPSGraph linears, no prefetch and zero weight cache budget.
Both builds computed the compact tables before sampling and
gathered modulation rows at these lengths. A [later comparison](#indexed-modulation-for-long-edits-with-caching-disabled)
enabled direct indexing. Hits, saves, cache failures and
performance priority are unchanged.

We compared retained main scales and fresh projection buffers
(A) with serial buffer reuse (B). Both builds used the gallery
teapot, lettering prompts, seed 777, six dense PDD evaluations
and FP32 VAE. Low-memory mode bypassed the vision and reference
VAE caches. Each edit started a fresh unprofiled process. Wall
time includes launch, tensor hashing and exit. Weight profiles
ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

| Tokens | Metric | A retained scales | B serial buffers | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 49.300 | 47.134 | −4.39% |
| 1,281 | DiT (s) | 39.913 | 37.814 | −5.26% |
| 1,281 | Sampled tree peak (GiB) | 7.387 | 6.179 | −16.35% |
| 1,281 | DiT physical peak (GiB) | 7.369 | 6.181 | −16.12% |
| 1,408 | Full edit (s) | 50.372 | 48.270 | −4.17% |
| 1,408 | DiT (s) | 40.794 | 38.624 | −5.32% |
| 1,408 | Sampled tree peak (GiB) | 7.455 | 6.227 | −16.48% |
| 1,408 | DiT physical peak (GiB) | 7.484 | 6.228 | −16.78% |
| 1,536 | Full edit (s) | 51.848 | 49.544 | −4.44% |
| 1,536 | DiT (s) | 41.891 | 39.719 | −5.19% |
| 1,536 | Sampled tree peak (GiB) | 7.516 | 6.288 | −16.33% |
| 1,536 | DiT physical peak (GiB) | 7.530 | 6.356 | −15.59% |

DiT physical peaks fell 1.17–1.26 GiB (15.59–16.78%) and sampled
process-tree peaks fell 1.21–1.23 GiB (16.33–16.48%).
Full edits took 2.10–2.30 s less (4.17–4.44%) and DiT time fell
5.19–5.32%. All four metrics improved in all nine interleaved
blocks. Each median reduction exceeded the corresponding spread
of both builds. Sampling can miss brief peaks.

All 36 timed edits matched pinned conditioning, embedding,
noise, latent and PNG hashes. Each ran 1,208 MPSGraph Q4 calls
with individual submissions and used gathered modulation.
Logical weight reads rose from 85,658,962,496 to 91,680,082,496
bytes per edit. Rereading main scales across the five later
passes adds 6,021,120,000 bytes. Physical storage traffic and
latency depend on the OS file cache. Results cover three
requests on one device.

[Contract, projections and controls](../kernel-agent/contract-long-off-serial.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-off-serial-v1.json)

## Indexed modulation for long edits with caching disabled

On M5 Max 36 GiB, H3 W4S64 low-memory edits with
`--no-modulation-cache` now index the in-memory modulation table
in both norms and gated residuals at 1,281–1,536 combined text
and vision tokens. This requires 1024² output, one 32×32
reference grid, blocking MPSGraph linears, no prefetch and zero
weight cache budget. The runtime computes tables before sampling.
Cache hits, successful saves, failed writes and performance
priority are unchanged.

We compared gathered rows (A) with direct indexing (B).
Both builds used the gallery teapot, lettering prompts, seed 777,
six dense PDD evaluations and FP32 VAE. Low-memory mode bypassed the vision and reference
VAE caches. Each edit started a fresh unprofiled process. Wall
time includes launch, tensor hashing and exit. Weight profiles
ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

| Tokens | Metric | A gathered | B indexed | Change |
| ---: | --- | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 47.177 | 45.767 | −2.99% |
| 1,281 | DiT (s) | 37.860 | 36.403 | −3.85% |
| 1,281 | Sampled tree peak (GiB) | 6.188 | 5.984 | −3.31% |
| 1,281 | DiT physical peak (GiB) | 6.226 | 5.922 | −4.87% |
| 1,408 | Full edit (s) | 48.246 | 46.677 | −3.25% |
| 1,408 | DiT (s) | 38.598 | 37.138 | −3.78% |
| 1,408 | Sampled tree peak (GiB) | 6.242 | 6.016 | −3.62% |
| 1,408 | DiT physical peak (GiB) | 6.274 | 5.958 | −5.04% |
| 1,536 | Full edit (s) | 49.616 | 48.016 | −3.22% |
| 1,536 | DiT (s) | 39.708 | 38.131 | −3.97% |
| 1,536 | Sampled tree peak (GiB) | 6.294 | 6.086 | −3.31% |
| 1,536 | DiT physical peak (GiB) | 6.352 | 6.028 | −5.10% |

Full edits took 1.41–1.60 s less (2.99–3.25%) and DiT time fell
3.78–3.97%. Sampled process-tree peaks fell 210–231 MiB
(3.31–3.62%) and DiT physical peaks fell 310–332 MiB (4.87–5.10%).
All four metrics improved in all nine interleaved blocks.
Each median reduction exceeded the corresponding spread of
both builds. Sampling can miss brief peaks.

All 36 timed edits matched the pinned conditioning, embedding,
noise, latent and PNG hashes. Both builds reused
serial projection buffers, issued 1,208 MPSGraph Q4 calls with
individual submissions and read 91,680,082,496 logical weight
bytes per edit. Results cover three requests on one device.

[Contract, probes and controls](../kernel-agent/contract-long-off-index.md) ·
[Prompts, timings and exclusions](../benchmarks/results/m5-max-36gb-long-off-index-v1.json)

## Two-reference preparation

For a 1024² H3 W4S64 edit with two references and low-memory
priority on M5 Max 36 GiB, the reference worker now limits the
MLX free-buffer cache to 4,096 MiB. This setting applies only
to that child. Active allocations and total footprint can exceed
the limit. The single-reference limit remains 1,536 MiB.

In a separate diagnostic edit, the reference worker accounted
for 12.199 GiB of the 12.272 GiB sampled peak. After the second
VAE encode, MLX reported 1.414 GiB active and 10.295 GiB cached
in the stock worker. Of four limits tested in both orders,
4,096 MiB was the largest that kept both worker peaks below
the previous 8.190 GiB DiT peak.

We compared the standard worker (A) with the limited worker (B)
on the seed-42 teapot prompt, gallery teapot first and Moka pot
second. Both used uncached references, disabled modulation caching,
six dense PDD evaluations, FP32 VAE and identical native binaries.
Isolated and full runs each used fresh processes, a warmup per
arm and ABBA, BAAB, ABBA. Values are medians of three block
medians.

| Metric | A standard | B limited | Change |
| --- | ---: | ---: | ---: |
| Isolated physical peak (GiB) | 12.276 | 6.925 | −43.59% |
| Isolated wall (s) | 2.684 | 3.412 | +27.12% |
| Full sampled tree peak (GiB) | 12.349 | 8.144 | −34.05% |
| Full wall (s) | 66.656 | 67.584 | +1.39% |
| Preparation in full edit (s) | 3.000 | 3.756 | +25.22% |
| DiT physical peak (GiB) | 8.104 | 8.130 | +0.32% |
| DiT wall (s) | 55.682 | 55.849 | +0.30% |

The full edit used 4.21 GiB less at the sampled peak and took
0.93 s longer. Both peak reductions exceeded the corresponding
spreads, with lower peaks in every block. The 1.39% wall increase
was within the 2% low-memory budget. The isolated worker was
0.73 s slower. The full edit includes launch, tensor hashing and
exit. Tree sampling can miss short peaks. These timings cover one
request on one device.

All 12 timed edits matched the pinned nine conditioning tensors,
tokens, embedding, noise, latent and PNG. Each kept individual
submissions, 1,208 MPSGraph Q4 calls and 85,658,962,496 logical
DiT weight bytes. The DiT peak was close to the overall peak.
A [follow-up study](#serial-buffers-for-two-references-with-modulation-caching-disabled)
changed DiT buffer reuse while keeping this worker fixed.

[Contract, screen and controls](../kernel-agent/contract-pair-preparation.md) ·
[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-pair-preparation-v1.json)

## Serial buffers for two references with modulation caching disabled

On M5 Max 36 GiB, 1024² H3 W4S64 low-memory edits with
`--no-modulation-cache` now reuse the serial DiT weight and scale
buffers for two 32×32 grids through 2,216 combined text and vision
tokens. This requires individual blocking MPSGraph projections,
no prefetch and a zero weight cache budget. Both builds gathered
modulation rows in this comparison. A [later study](#indexed-modulation-for-two-references-with-caching-disabled)
enabled indexing with the same buffers. A [separate comparison](#serial-projection-buffers-on-two-reference-modulation-cache-hits)
covers cache hits. This experiment kept successful saves, failed
writes, other image counts and performance priority unchanged.

We compared fresh projection buffers with retained main scales
(A) against serial buffer reuse (B). The teapot prompt used the
gallery teapot then Moka pot, seed 42 (2,131 tokens). The lettering
prompt used Moka pot then teapot, seed 777 (2,216 tokens). Both
builds used the same 4,096 MiB MLX free-buffer limit, bypassed
conditioning caches, eager modulation, six dense PDD evaluations
and FP32 VAE.

Each length used a warmup per build followed by ABBA, BAAB, ABBA.
Each unprofiled edit ran in a fresh process. Full time includes
launch, tensor hashing and exit. Values are medians of three block
medians. Spread is max/min minus one within each build.

| Tokens | Metric | A retained scales | B serial buffers | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,131 | Full edit (s) | 69.537 | 66.863 | −3.85% | 0.46% / 0.13% |
| 2,131 | DiT (s) | 57.476 | 54.979 | −4.34% | 0.08% / 0.33% |
| 2,131 | Preparation (s) | 3.909 | 3.843 | −1.68% | 1.66% / 1.21% |
| 2,131 | Sampled tree peak (GiB) | 8.153 | 6.939 | −14.88% | 0.56% / 0.56% |
| 2,131 | DiT physical peak (GiB) | 8.121 | 6.917 | −14.82% | 1.30% / 0.94% |
| 2,216 | Full edit (s) | 70.414 | 67.789 | −3.73% | 1.46% / 0.94% |
| 2,216 | DiT (s) | 58.470 | 55.793 | −4.58% | 1.58% / 1.02% |
| 2,216 | Preparation (s) | 3.920 | 3.856 | −1.62% | 2.60% / 1.89% |
| 2,216 | Sampled tree peak (GiB) | 8.204 | 6.988 | −14.83% | 0.55% / 0.74% |
| 2,216 | DiT physical peak (GiB) | 8.208 | 6.957 | −15.25% | 1.73% / 0.89% |

The sampled process-tree peak fell 1.21–1.22 GiB and DiT physical
peak fell 1.20–1.25 GiB. Full wall time fell 2.62–2.67 s and DiT
time fell 4.34–4.58%. Both peaks and both times improved in every
block. Each median reduction exceeded both corresponding spreads.
Preparation used the same code in both builds. Independent peak
sampling can miss short spikes, so the tree estimate can be
slightly below the DiT value.

All 24 timed edits matched pinned tokens, conditioning, embedding,
noise, latent and PNG hashes. Each ran 1,208 MPSGraph Q4 calls.
DiT logical weight reads rose from 85,658,962,496 to 91,680,082,496
bytes. Rereading scales on five later passes adds 6,021,120,000
logical bytes per edit. Physical storage traffic and latency
depend on the OS file cache. These results cover two requests
on one machine.

[Contract and reproduction](../kernel-agent/contract-pair-off-serial.md) ·
[Raw measurements, exclusions and hashes](../benchmarks/results/m5-max-36gb-pair-off-serial-v1.json)

## Indexed modulation for two references with caching disabled

On M5 Max 36 GiB, H3 W4S64 low-memory edits with two 32×32
reference grids and `--no-modulation-cache` now index the compact
BF16 table in both normalization and gated residuals. This requires
1024² output, at most 2,216 combined text and vision tokens,
individual blocking MPSGraph submissions, no prefetch and zero
weight cache budget. Both builds kept the same behavior on hits,
saves, failed writes, other reference counts and performance priority.
A [later study](#serial-projection-buffers-on-two-reference-modulation-cache-hits) changed buffer reuse on hits.

We compared gathered rows (A) with direct indexing (B).
The 2,131-token request used the teapot prompt, teapot then
Moka pot and seed 42. The 2,216-token request used the lettering
prompt, Moka pot then teapot and seed 777. Both builds used
serial projection buffers, the 4,096 MiB MLX free-buffer limit
during preparation, bypassed conditioning caches, eager table
computation, six dense PDD evaluations and FP32 VAE.

Each length used a warmup per build followed by ABBA, BAAB, ABBA
in fresh unprofiled processes. Full time includes launch, tensor
hashing and exit. Values are medians of three block medians.
Spread is max/min minus one within each build.

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,131 | Full edit (s) | 66.322 | 64.346 | −2.98% | 0.16% / 0.10% |
| 2,131 | DiT (s) | 54.429 | 52.463 | −3.61% | 0.11% / 0.12% |
| 2,131 | Preparation (s) | 3.849 | 3.854 | +0.14% | 0.96% / 0.40% |
| 2,131 | Sampled tree peak (GiB) | 6.965 | 6.804 | −2.32% | 1.06% / 0.57% |
| 2,131 | DiT physical peak (GiB) | 6.913 | 6.608 | −4.42% | 0.29% / 0.64% |
| 2,216 | Full edit (s) | 67.126 | 65.424 | −2.54% | 0.15% / 0.31% |
| 2,216 | DiT (s) | 55.064 | 53.435 | −2.96% | 0.34% / 0.48% |
| 2,216 | Preparation (s) | 3.894 | 3.881 | −0.33% | 0.96% / 1.27% |
| 2,216 | Sampled tree peak (GiB) | 6.970 | 6.784 | −2.66% | 0.20% / 0.47% |
| 2,216 | DiT physical peak (GiB) | 6.965 | 6.600 | −5.25% | 1.72% / 0.00% |

Full wall time fell 1.70–1.98 s (2.54–2.98%) and DiT time fell
2.96–3.61%. Both improved in all six blocks, with median gains
above both corresponding spreads. The DiT physical peak fell
313–374 MiB and the sampled process-tree peak fell 165–190 MiB.
Tree sampling can miss short peaks. These measurements cover
two requests on one device.

All 24 timed edits matched the pinned tokens, conditioning,
embedding, noise, latent and PNG hashes. Both builds ran 1,208
MPSGraph Q4 calls and read 91,680,082,496 logical DiT weight
bytes per edit. Separate 2,131-token profiles confirmed 1,200
main weight reads and 1,200 main scale reads on each build.

Direct indexing avoids six expanded BF16 outputs per block.
The operator probe measures both norms and gated residuals,
excluding attention, projections and weight reads. All four
outputs matched bitwise at both shapes. Avoided output counts
six tensors of shape [rows, 5376] per block. Physical memory
depends on tensor lifetimes and allocator reuse.

| Rows | A gathered (ms) | B indexed (ms) | Change | Avoided output (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 5,203 | 17.989 | 11.146 | −38.04% | 320.11 |
| 5,288 | 18.000 | 11.141 | −38.11% | 325.34 |

[Contract and reproduction](../kernel-agent/contract-pair-off-index.md) ·
[Raw measurements, exclusions and hashes](../benchmarks/results/m5-max-36gb-pair-off-index-v1.json)

## Serial projection buffers on two-reference modulation cache hits

On M5 Max 36 GiB, H3 W4S64 low-memory edits with two 32×32
reference grids now reuse the serial DiT weight and scale buffers
on a modulation cache hit through 2,216 combined text and vision
tokens. This requires 1024² output, individual blocking MPSGraph
projections, no prefetch and zero weight cache budget. Both
builds gathered modulation rows on hits in this comparison.
A [later study](#indexed-modulation-on-two-reference-low-memory-cache-hits)
enabled indexing. This experiment preserved successful saves,
cache failures, disabled caching, other counts and performance.

We compared fresh projection buffers with retained main scales
(A) against serial reuse (B). We primed a private directory per
build with the teapot prompt, gallery teapot then Moka pot and
seed 42. Each build reopened its own file for that request
(2,131 tokens) and the lettering prompt with Moka pot then
teapot and seed 777 (2,216 tokens). Both builds used a 4,096 MiB
MLX free-buffer limit during preparation, bypassed vision and
reference VAE caches, six dense PDD evaluations and FP32 VAE.

Each length used a warmup per build followed by ABBA, BAAB, ABBA
in fresh unprofiled processes. Full time includes launch, tensor
hashing and exit. We checked cache file integrity outside the
timed region. Values are medians of three block medians.
Spread is max/min minus one within each build.

| Tokens | Metric | A retained scales | B serial buffers | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,131 | Full edit (s) | 64.770 | 62.151 | −4.04% | 0.21% / 0.30% |
| 2,131 | DiT (s) | 52.980 | 50.382 | −4.90% | 0.41% / 0.32% |
| 2,131 | Preparation (s) | 3.765 | 3.783 | +0.48% | 1.19% / 0.55% |
| 2,131 | Sampled tree peak (GiB) | 8.087 | 6.865 | −15.11% | 0.42% / 0.05% |
| 2,131 | DiT physical peak (GiB) | 8.099 | 6.921 | −14.54% | 1.08% / 0.44% |
| 2,216 | Full edit (s) | 65.566 | 63.006 | −3.90% | 0.10% / 0.13% |
| 2,216 | DiT (s) | 53.674 | 51.068 | −4.86% | 0.08% / 0.32% |
| 2,216 | Preparation (s) | 3.729 | 3.798 | +1.86% | 0.78% / 0.83% |
| 2,216 | Sampled tree peak (GiB) | 8.137 | 6.909 | −15.10% | 0.23% / 0.23% |
| 2,216 | DiT physical peak (GiB) | 8.258 | 6.900 | −16.44% | 2.29% / 1.92% |

The sampled process-tree peak fell 1.22–1.23 GiB and the DiT
physical peak fell 1.18–1.36 GiB. Full wall time fell 2.56–2.62 s
(3.90–4.04%) and DiT time fell 4.86–4.90%. All four metrics
improved in every block, with median gains above the corresponding
spreads of both builds. Preparation used the same code and took
0.02–0.07 s longer on B. The sampled tree can miss brief peaks
and read below the DiT lifetime peak.

All 24 timed hits matched pinned tokens, conditioning, embedding,
noise, latent, PNG and table payload hashes. Each ran 1,208
MPSGraph Q4 calls. Logical DiT weight reads rose from 59,516,883,008
to 65,538,003,008 bytes. The five later passes reread 6,021,120,000
scale bytes in total. Physical storage traffic and latency depend
on the OS file cache. These timings cover two requests on one
machine.

[Contract and reproduction](../kernel-agent/contract-pair-hit-serial.md) ·
[Raw measurements, exclusions and hashes](../benchmarks/results/m5-max-36gb-pair-hit-serial-v1.json)

## Indexed modulation on two-reference low-memory cache hits

On M5 Max 36 GiB, H3 W4S64 low-memory edits with two 32×32
reference grids now index the saved BF16 modulation table in
both norms and gated residuals on a cache hit. This requires
1024² output, at most 2,216 combined text and vision tokens,
individual blocking MPSGraph submissions, no prefetch and zero
weight cache budget. Successful saves, failed writes, disabled
caching, other image counts and performance priority are unchanged.

We compared gathered rows (A) with direct indexing (B), keeping
serial projection buffers on both builds. We primed a private
directory per build with the teapot prompt, gallery teapot then
Moka pot and seed 42. Each build reopened its own file for that
request (2,131 tokens) and the lettering prompt with Moka pot
then teapot and seed 777 (2,216 tokens). Both builds used a
4,096 MiB MLX free-buffer limit during preparation, bypassed vision
and reference VAE caches, six dense PDD evaluations and FP32 VAE.

Each length used a warmup per build followed by ABBA, BAAB, ABBA
in fresh unprofiled processes. Full time includes launch, tensor
hashing and exit. We checked cache file integrity outside the
timed region. Values are medians of three block medians.
Spread is max/min minus one within each build.

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,131 | Full edit (s) | 62.099 | 60.200 | −3.06% | 0.10% / 0.52% |
| 2,131 | DiT (s) | 50.285 | 48.414 | −3.72% | 0.22% / 0.55% |
| 2,131 | Preparation (s) | 3.796 | 3.737 | −1.56% | 2.45% / 1.49% |
| 2,131 | Sampled tree peak (GiB) | 6.901 | 6.791 | −1.59% | 0.45% / 0.49% |
| 2,131 | DiT physical peak (GiB) | 6.860 | 6.523 | −4.92% | 1.59% / 1.00% |
| 2,216 | Full edit (s) | 62.846 | 61.007 | −2.93% | 0.13% / 0.19% |
| 2,216 | DiT (s) | 50.967 | 49.135 | −3.60% | 0.04% / 0.14% |
| 2,216 | Preparation (s) | 3.808 | 3.783 | −0.66% | 2.10% / 0.77% |
| 2,216 | Sampled tree peak (GiB) | 6.909 | 6.885 | −0.34% | 0.64% / 1.89% |
| 2,216 | DiT physical peak (GiB) | 6.877 | 6.534 | −4.99% | 0.51% / 0.41% |

Full wall time fell 1.84–1.90 s (2.93–3.06%) and DiT time fell
3.60–3.72%. Both times improved in all six blocks with median
reductions above both corresponding spreads. DiT physical peaks
fell 346–351 MiB. The sampled process-tree peak fell 112 MiB at
2,131 tokens. At 2,216 tokens the 24 MiB (0.34%) difference was
smaller than the spread of either build. Tree sampling can miss
short peaks. These results cover two requests on one device.

All 24 timed hits matched pinned tokens, conditioning, embedding,
noise, latent, PNG and table payload hashes. Both builds issued
1,208 MPSGraph Q4 calls and read 65,538,003,008 logical DiT
weight bytes per hit. Separate 2,131-token profiles confirmed
1,200 main weight reads and 1,200 main scale reads on each build.

Direct indexing avoids six expanded BF16 outputs per block.
The operator probe measures both norms and gated residuals,
excluding attention, projections and weight reads. All four
outputs matched bitwise at both shapes. Avoided output counts
six tensors of shape [rows, 5376] per block. Physical memory
depends on tensor lifetimes and allocator reuse.

| Rows | A gathered (ms) | B indexed (ms) | Change | Avoided output (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 5,203 | 13.151 | 8.234 | −37.39% | 320.11 |
| 5,288 | 13.720 | 8.256 | −39.83% | 325.34 |

[Contract and reproduction](../kernel-agent/contract-pair-hit-index.md) ·
[Raw measurements, exclusions and hashes](../benchmarks/results/m5-max-36gb-pair-hit-index-v1.json)
