# W4 operator optimization

The campaign compared Onyx kernels with the MIT-licensed MLX Steel affine QMM implementation. The custom SIMD candidate improved isolated kernels, and cached MPSGraph remained the fastest measured end-to-end H3 path. [Kernel evidence](../benchmarks/results/m5-max-36gb-q4-kernel-variants-v1.json)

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

`native-generate --dit-cache-mib 10240` uses a 10 GiB budget with the default MPSGraph kernel. With the timestep modulation table already cached, this budget covers the repeatedly read W4 weights on the benchmark model. The DiT stage reports the applied budget and the observed weight reads.

With the same 1024×1024 request, same native binary, and a warm modulation table, the median of three paired end-to-end runs fell from **30.69 s to 24.96 s**. Native DiT fell from 20.11 s to 16.76 s. The cached runs recorded 2,015 weight hits and read 11,329,849,920 bytes per run, compared with 59,514,797,120 bytes with weight caching off. Peak sampled process-tree RSS rose from 1.79 GiB to 7.09 GiB. All PNGs matched byte for byte and system swap usage was unchanged at sample boundaries.

The 4096×4096 stress run produced the same PNG hash with this budget. It increased system swap by about 853 MiB and took 318.46 s overall, including 105.26 s in VAE. Keep the default weight budget for 16 MP on this machine. [Paired measurements and stress run](../benchmarks/results/m5-max-36gb-dit-weight-residency-v1.json)

## DiT weight prefetch on MacBook Air M4

The 1024×1024 teapot retest used an M4 with 10 GPU cores, 24 GiB of unified memory, macOS 26.2, and battery power. Each configuration had one warmup and three measured runs in rotating order. All runs used the same W4 pack, `max-quality` profile, seed 42, and six PDD evaluations.

| Native binary and setting | End-to-end samples | Median total | Median DiT | Peak process-tree RSS |
| --- | --- | ---: | ---: | ---: |
| 0.3.1 release | 174.98 / 192.19 / 173.26 s | 174.98 s | 143.48 s | 1.79 GiB |
| Prefetch branch, disabled | 179.54 / 196.47 / 171.72 s | 179.54 s | 148.80 s | 1.79 GiB |
| Prefetch branch, enabled | 177.23 / 184.61 / 159.54 s | 177.23 s | 145.17 s | 1.79 GiB |

Enabling prefetch lowered the median by 1.3% on the same binary. The median with prefetch disabled was 2.6% higher than the release. The sample ranges overlap across all three configurations, so this run cannot establish either a repeatable speedup or a default-path regression. An earlier two-sample comparison per mode on AC power measured a 6.5% lower median with prefetch. The two comparisons used different power conditions and sample counts. The M5 Max still needs its own comparison.

All teapot PNG hashes matched. Earlier paired Moka pot and jet engine outputs also matched byte for byte. The Moka pot title remained legible, and the dense Chinese labels retained the same spelling errors in both outputs. The prefetch path reorders weight reads for one block ahead and uses the same numerical path. The memory column reports sampled process RSS. Metal allocations are recorded separately at DiT step boundaries. [Per-run timings, hashes, and build details](../benchmarks/results/m4-air-24gb-dit-prefetch-v1.json)

To measure prefetch with the local W4 package, use the following command. Omit `--dit-prefetch` for the control, and alternate the modes for repeated measurements.

```bash
uv run python benchmarks/run_native.py --case benchmarks/requests/teapot-1024.json \
  --label m4-prefetch --target config/targets/m4-air-24gb.json --dit-prefetch
```

## Correctness and profiling

MLX reference latents correlated 0.9962 with the native MPSGraph path. MPSGraph and native BF16 SIMD latents correlated 0.9973. Image SSIM against the MLX reference was 0.9812 for native MPSGraph and 0.9553 for native BF16 SIMD. The streamed MLX reference took 225.4 s for this comparison and native MPSGraph took 36.8 s.

- A probe initially interpreted BF16 output as FP16. Correcting the readback recovered agreement with CPU reference, including a Steel runtime check on the `m=69` edge tile.
- On the tested Metal 4 driver, a third encoder that consumed a buffer written by the immediately preceding encoder was silently skipped. A separate output conversion command buffer worked around the issue. Direct BF16 removed the conversion passes.
- FP16 residuals exceeded 65,504 near block 14 and produced NaNs. BF16 kept the range needed by the VAE.
- The isolated MPSGraph result included graph compilation. Production reused compiled graphs and measured roughly 0.4–2 ms for QKV calls that the probe reported at 106 ms.
- An apparent 377 non-finite baseline latent values came from reading FP32 storage as `uint16`. The FP32 values were finite.

`ONYX_SIMD_SKIP_ODD` alternated paths within one run. The measured average was 0.347 s per block on MPSGraph and 0.825 s on SIMD, a 2.38× gap. Cross-check equations agreed within 0.8 s. Thermal drift was +2.6% and +6.8% respectively, leaving a gap in in-context efficiency. Legacy GPU stage counters asserted on the reference device, its runtime did not expose the MTL4 counter-heap selector, and Instruments tracing required Xcode.

## Fuse each DiT block into one MPSGraph

The per-op profile attributed 60% of a block to the four W4 linears and the
rest to dispatch overhead: `GraphSession::run` executes one MPSGraph per op
with one output allocation per call (~15 dispatches and ~15 allocations per
block per step). `ONYX_DIT_FUSED=1` composes the whole block — two modulated
RMS norms, four dequantize+matmul linears, fused QKV attention with rope,
gated SiLU, two gated residuals — into one cached MPSGraph shared by all 50
blocks; per-block weights stay streaming feeds, so packing, dtypes, and the
memory plan are unchanged.

Paired alternating measurements on the 36 GiB M5 Max (teapot 1024, W4, seed
42, modulation cache off): native DiT median 31.99 s → 24.55 s (1.30×),
whole image 42.19 s → 34.48 s, peak memory unchanged at ~1.8 GiB. The fused
graph also gathers the six modulation parts in-graph (the per-op path copies
~82 MB per block per step on the CPU); MPSGraph `gatherAlongAxis` is
take-along-axis and cannot do full-row gathers — `gatherND` with depth-1
indices is the correct composition. Outputs are deterministic per path; the
fused path differs from the default in kernel scheduling, not math —
per-block audits show fp16-rounding-level divergence (max relative 0.001) and
image SSIM 0.9865 against the default output. [Contract and episodes](../kernel-agent/contract-dit-fused-block.md) [Measurements](../benchmarks/results/m5-max-36gb-dit-fused-block-v1.json)

One integration pitfall cost a full episode: keying the graph cache by block
prefix created 50 MPSGraph instances, each pinning its own dequant
intermediates (60+ GB before the fix). MPSGraph memory pools are per
instance; fused-engine cache keys must be shape-only.

## Stack weight prefetch and the modulation cache on the fused block

The fused block removed dispatch overhead but left weight I/O untouched: one
1024×1024 request reads 85.66 GB in the DiT stage, and a profiled fused run
spent 15.34 s reading weights against 10.22 s of block GPU time. On the
settled 36 GiB M5 Max (teapot 1024, W4 streaming, seed 42, 25 s pause between
runs) the two effects separate cleanly.

| Configuration | Native DiT | Whole image | DiT weight bytes read |
| --- | ---: | ---: | ---: |
| Per-op, no prefetch | 32.26 s | 42.46 s | 85,656,876,608 |
| Per-op, `--dit-prefetch` | 23.70 s | 34.71 s | 85,656,876,608 |
| `ONYX_DIT_FUSED=1`, no prefetch | 25.34 s | 37.21 s | 85,656,876,608 |
| `ONYX_DIT_FUSED=1`, `--dit-prefetch` | 18.40 s | 28.65 s | 85,656,876,608 |
| `ONYX_DIT_FUSED=1`, `--dit-prefetch`, modulation cache hit | 13.59 s | 23.59 s | 59,514,797,120 |

Prefetch and fusion are independent: 1.36× and 1.27× on their own, 1.75×
together, and 2.37× with a warm modulation table. Prefetch hides the reads
behind the block — residual wait stays under 5 ms per request while 13.03 s of
reads run on the background thread — and the modulation cache removes 50
synchronous `adaln_proj` reads of 520 MB each that prefetch never covered.
Output hashes are unchanged within each path, because both options only move
data. [Contract and episodes](../kernel-agent/contract-dit-weight-io.md)
[Measurements](../benchmarks/results/m5-max-36gb-dit-weight-io-v1.json)

Two batches were discarded during this work. With system swap at 12.15 GB of
13.3 GB, one configuration ranged 17.3–39.1 s inside a single batch and pair
ratios inverted. Sample `vm.swapusage` before every run and void any batch
whose per-configuration spread exceeds 5%.

Profiling the winning configuration leaves 10.84 s of 13.85 s in
`fused-dit-block` (36.1 ms per block) and 0.27 s in every other op, so the
DiT stage now sits at the MPSGraph dequantize+matmul ceiling. A second prefetch
depth and mmap-backed weight mapping were rejected for lack of headroom.

Prefetch and the modulation cache are on by default in `onyx native-generate`
since 2026-12-05: prefetch whenever the DiT weight-cache budget is zero, and
the modulation cache under `artifacts/cache/modulation` (override with
`ONYX_MODULATION_CACHE` or `--modulation-cache`, disable with
`--no-dit-prefetch` and `--no-modulation-cache`). `ONYX_DIT_FUSED` stays
opt-in because it changes the numeric path rather than only data movement.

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

Diagnostic environment variables include `ONYX_SIMD_SKIP_ODD=1` for mixed-path measurements, `ONYX_SIMD_NOWAIT=1` for deferred waits, and `ONYX_GPU_COUNTERS=1` for counter probes on eligible devices.
