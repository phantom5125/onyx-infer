# H3 DiT Q4 projection on 0.5.0

Base cab31e8, Apple M5 Max 36 GB, batch-one max-quality H3 W4 with six PDD evaluations. Issue [#18](https://github.com/phantom5125/onyx-infer/issues/18) measured 11.41 s for 1,208 Q4 calls in an 18.71 s profiled 1024² request. Its separate 7cc63e4 experiment measured 8.637 ms at 1093 × 21504 × 5376 on MPSGraph and 6.096 ms with staged NAX. Its whole-image measurement included graph batching and the residual gate.

1. Isolate the original FP32-scale staged projection in the 0.5.0 runtime and report effective dispatches through the existing RunRecord. Keep this DiT path opt-in. Preserve package layout, output dtype, graph submission, gate, text encoder and fallback selection.
2. Test 128 rows per threadgroup to reuse each unpacked 64 × 64 weight tile across twice as many activations. Compare to the accepted 64-row tile at the production row count before whole-image validation. Consider further tiles only while measurements improve.

Inputs are two-dimensional BF16 activations, packed symmetric Q4S64 and FP32 scales. Use (nibble − 8) × scale with one BF16 rounding before FP32 accumulation and BF16 output. Preserve MPSGraph for small or incompatible shapes. Check sampled CPU error with the existing engine probe (BF16 absolute tolerance 0.05 + 0.0125 × abs(reference), maximum relative error at most twice the incumbent), plus exact BF16 comparisons for the optimized path including the final partial tile. Require full Release CTest. Compare end-to-end PNG and latent SHA-256 for all runs.

Use the teapot-1024 request, warm modulation cache, same binary and profile, at least three interleaved four-run blocks, ABBA/BAAB/ABBA. Retain raw samples and accept strict median improvements with at most 5% spread in the per-arm block medians. Measure whole process, launcher and DiT separately. Record memory and swap and run a second prompt for correctness. No default change. Reject incorrect or slower tiles and stop after two consecutive misses, within eight episodes.

### Adjacent submission experiment

The first warmup recorded 1,200 eligible projections, each of which commits and waits. After the tile trial, evaluate putting their encoders and the dependent graph operations on one queue with at most two blocks in flight. Reuse the bounded submission implementation in 7cc63e4. Limit this trial to DiT, report the configured depth in the execution record and drain before the sampling-step boundary. Compare stock with the integrated path (including the existing in-place gate) in a fresh same-binary campaign. The isolated projection measurement remains a separate comparison.

For the final integrated binary, compare three arms: stock A, projection alone B, and projection plus depth-two DiT submission and in-place gate C. Warm each arm once, then run ABCCBA / CBAABC / ABCCBA. Removing the third arm from each comparison yields the same paired four-run blocks. Use the spread (maximum minus minimum divided by median) of each arm's block medians. Measure an additional 4K stock/integrated correctness and memory pair separately.

A second 128-row tile can keep 16 rows per SIMD group, using eight groups in the threadgroup. This tests whether the cost of 32 rows per group in the first tile outweighed its increased weight reuse. Require strict improvement over the 64-row tile on both real large projections before integrating it.

### Reproduction

Build with `cmake -S . -B .build -DCMAKE_BUILD_TYPE=Release`, `cmake --build .build`, and `ctest --test-dir .build --output-on-failure`. Configure `ONYX_Q4_TEST_PACK` with the real Q4 probe pack to include all native tests. The two large projection probes use `.build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack blocks.0.attn.qkv_proj 1093 --exact` and the same command with `blocks.0.mlp.fc1`. This mode caches the selected weight and compares every output element.

For whole-image runs use `python benchmarks/run_native.py --case benchmarks/requests/teapot-1024.json --label teapot` with `--priority performance` for the integrated path. The table records the historical ablation binary and its experimental controls. Unset `ONYX_PROFILE`. For the raw hash and lifetime-memory comparison, the local measurement harness used the launcher and sampler from 7cc63e4 with `--measure-dit`, which wraps the DiT child with macOS time -l and hashes the latent before temporary-file cleanup. Measure native process RSS, physical footprint and change in system swap separately. Batched per-operation profile times cover host encoding. The generation and DiT stage wall times cover completion.

| Arm | ONYX_DIT_Q4_NAX_FP32 | ONYX_DIT_GRAPH_BATCH | ONYX_DIT_METAL_GATE |
| --- | --- | --- | --- |
| A | 0 | 0 | 0 |
| B | 1 | 0 | 0 |
| C | 1 | 2 | 1 |

The numeric dispatch requires unbiased rank-two BF16 activations, at least 256 rows, 64-column and 64-inner-dimension alignment, group 64, aligned buffers and Apple GPU family 10 support. The existing Q4 backend selection must resolve to MPSGraph. Submission depths 1 and 2 finish the current block or keep its work in flight, respectively. Each step drains its last block before generating the next latent.

With the gate and two-block submission fixed, use a fourth arm D (MPSGraph projections) against C to attribute the Q4 contribution inside the fast path. Warm D and C, then run DCCD / CDDC / DCCD and compare the same median and hash gates.

## E1 · Individual FP32-scale Q4 submissions · 2026-11-30

Rejected as a standalone latency optimization. The first teapot batch matched both hashes and the candidate's process-time block medians drifted 6.64%. The final-binary three-arm repeat met the drift gate. Stock process time was 18.116 s and the standalone candidate was 19.143 s, with native DiT at 14.149 and 15.220 s. Physical footprint fell from 6.45 to 4.28 GiB. The exact projection primitive remains available to the batched experiment.

## E2 · 128 rows with four SIMD groups · 2026-11-30

Rejected. The real FFN expansion returned identical BF16 values but took 11.316 ms versus 8.053 ms for the 64-row incumbent in the 61-call repeat. FFN block-median spread stayed under 0.13% in both arms. The QKV repeat exceeded the 5% drift limit, so it supplies correctness evidence only.

## E3 · Bound dependent submissions at two DiT blocks · 2026-11-30

Promoted the opt-in integrated configuration at 1024². The same Release executable took 11.084 s for the full process and 7.196 s for DiT. Median DiT physical footprint was 4.88 GiB. Each arm completed six timed requests, each hit the modulation cache, and all 18 requests matched the same latent and PNG hashes. Process-time block medians varied by 1.27% or less per arm (rounded). Sample boundaries showed zero swap change. The second 1024² prompt also preserved both hashes, measuring 18.560 s stock and 11.413 s integrated in one pair. CTest passed 26/26 with real-weight probes and MLX enabled, including a two-block cross-submission dependency check. Python passed 80/80 including optional depth round-trip and legacy records.


Holding the gate and submission depth fixed isolated the exact Q4 kernel's contribution. MPSGraph projections took 14.107 s per process and 10.229 s in DiT. Staged NAX took 11.101 and 7.199 s respectively (1.27× complete-process speed). Each arm ran six times after warmup. Both hashes matched and timing spread stayed below 1% for each metric. The normal 0.5.0 replay entry point preserved the PNG hash and wrote depth 2 and 1,200 NAX dispatches into its protobuf RunRecord.

The single warm 4096² pair measured 212.515 s stock and 168.042 s integrated (1.26× observed). DiT took 191.306 and 147.114 s. Peak DiT physical footprint rose from 12.10 to 13.22 GiB. Both hashes matched and sampled swap change was zero. This pair validates output and memory at 4K. Repeated 4K timing and cross-device validation remain open.

## E4 · 128 rows with eight SIMD groups · 2026-11-30

Rejected. Keeping 16 accumulator rows per SIMD group preserved all BF16 outputs. At 1,093 rows the FFN expansion measured 8.152 ms versus 8.053 ms for the incumbent and lost in all three blocks, with block-median spread below 0.13%. QKV again exceeded the drift limit. The shipped opt-in kernel retains the 64-row tile.

[Raw samples, block medians, build hashes and replay verification](../benchmarks/results/m5-max-36gb-dit-q4-050-v1.json)

The priority integration on main ec704fe passed 26 native and 85 Python tests. Stock-profile replay remains available for historical trials. On the M5 Max the named performance replay recorded depth two, Metal gate and 1,200 exact NAX projections. Low-memory recorded depth zero and 1,208 MPSGraph projections. Both produced the same pinned PNG hash with conflicting inherited tuning variables. See the integrated_priority_replays section of the raw evidence.
