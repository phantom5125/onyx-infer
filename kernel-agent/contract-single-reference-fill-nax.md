# FP32-scale NAX on a single-reference modulation cache fill

2026-12-22 · [#114](https://github.com/phantom5125/onyx-infer/issues/114)
· baseline 76380f5 · Apple M5 Max 36 GiB · H3 W4S64

The [previous first fills](../benchmarks/results/m5-max-36gb-single-reference-nax-v1.json)
used 1,208 MPSGraph Q4 calls and took 26.997 and 27.062 s in DiT.
Their DiT physical peaks differed (10.289 and 11.630 GiB). Both
computed all modulation tables before sampling. Measure repeated
fills against fresh controls with identical reference cache states.

## Scope and decision

A uses MPSGraph Q4 on a fill. B enables the existing staged FP32-scale
NAX path for eligible block projections after a successful save
(`miss`). Limit B to performance priority, MPSGraph linear backend,
1024² output, one 32×32 grid, at most 1,185 conditioning tokens,
prefetch, zero weight cache budget and exactly 36 GiB on M5 Max.
Keep gathered modulation on fills, depth two, retained scales,
dense attention, RNG, six PDD steps and FP32 VAE. Preserve Q4S64
zero point 8, FP32 scales, BF16-rounded weights, BF16 inputs and
outputs and FP32 accumulation. No new buffers, options, cache keys
or pack format changes. Keep current behavior on all other paths.

Require Release CTest and pytest before timing. Repeat the
[single-reference projection and dependency checks](contract-single-reference-nax.md#reproduction)
at 3,148 and 3,233 rows. Require real NAX dispatch, lower median
for all eight shapes and identical BF16 words. Check 96 FP64 dot
products per shape with BF16-rounded weights. Require finite values
and absolute error at most `0.05 + 0.005 * abs(expected)`. Bitwise
equality implies equal relative errors.

Require exact conditioning, embedding, initial noise, latent and PNG
against [pinned identities](../benchmarks/results/m5-max-36gb-single-reference-nax-v1.json).
Verify table digest and per-build cache identity, 1,208 total Q4 calls
and 85,658,962,496 logical bytes on fills. Check subsequent hits in
both arms. Include seed 43, lettering, 1,186 tokens, two references,
low-memory, disabled cache, failed save and 4096² controls.

Rotate ABBA, BAAB, ABBA with 12 repetitions per operator block and
one per full block. Compare medians of three block medians. Exclude
swap growth and overlapping native work. Repeat if either arm has
over 5% timing spread (max/min minus one for probe, DiT or wall).
Keep exclusions. Require lower DiT and wall in all blocks with median
gains exceeding the larger corresponding spread. Allow at most 1%
growth in median sampled process-tree and DiT lifetime physical peaks.
Keep A on uncertainty.

## Reproduction

```bash
.venv/bin/python tools/native_validate.py --suite contract --label fill-nax
for rows in 3148 3233; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-exact
  done
done
```

Follow the [single-reference procedure](contract-pipelined-reference.md#reproduction)
with one change to cache handling. Use a fresh process and a unique
empty `--modulation-cache` directory for every timed fill, keeping
the two private conditioning caches per arm. Prime vision and VAE
with a separate excluded edit on each build. Run one excluded fill
warmup per arm with warm conditioning before timing the seed-42
teapot edit. Check that every saved file starts with its filename
key followed by the SHA-256 digest of the remaining payload. Compare
the payload digest across builds. The key includes the executable,
so compare complete file hashes within each build only. Reopen saved
directories on the same build for hit controls. Keep the Metal
library identical. Wall time includes child launch, tensor checksums
and child exit.

The isolated probes use real resident block-zero weights and
deterministic synthetic BF16 activations. Each `samples` array
follows its adjacent `order` repeated 12 times. A correctness call
and four warmups per arm precede the measurements. Each probe
recorded 77 NAX calls, including those initial calls. The CTest
compares both dependent graph outputs after draining the queue.

| Block-zero projection (N × K) | Rows | A (ms) | B (ms) | Change |
| --- | ---: | ---: | ---: | ---: |
| QKV (21504 × 5376) | 3148 | 18.990 | 17.916 | −5.66% |
| Attention output (5376 × 7168) | 3148 | 6.104 | 5.810 | −4.81% |
| FC1 (28672 × 5376) | 3148 | 25.353 | 23.842 | −5.96% |
| FC2 (5376 × 14336) | 3148 | 13.301 | 10.827 | −18.60% |
| QKV (21504 × 5376) | 3233 | 19.524 | 18.444 | −5.53% |
| Attention output (5376 × 7168) | 3233 | 6.242 | 5.957 | −4.57% |
| FC1 (28672 × 5376) | 3233 | 26.110 | 24.535 | −6.03% |
| FC2 (5376 × 14336) | 3233 | 13.282 | 11.098 | −16.45% |

All 388,781,568 BF16 outputs matched. All 768 CPU samples passed
their value-dependent tolerances. The largest sampled absolute error
was 0.114665 for FC2. Maximum probe spread was below 1.20%. These
synchronous timings exclude table generation, streaming and graph
overlap. Only full edits measure the cost of saving the tables.

## Episode 1 · 2026-12-22

| Median | A MPSGraph | B NAX with fallback | Change | Spread A / B |
| --- | ---: | ---: | ---: | ---: |
| Wall (s) | 32.271 | 28.040 | −13.11% | 0.30% / 0.40% |
| DiT (s) | 27.148 | 22.999 | −15.28% | 0.05% / 0.12% |
| Sampled tree peak (GiB) | 10.262 | 6.771 | −34.02% | 0.07% / 0.02% |
| DiT physical peak (GiB) | 10.225 | 6.752 | −33.97% | 0.09% / 0.91% |
| Prefetch wait (ms) | 3320.406 | 3220.952 | −3.00% | 0.88% / 1.03% |

All three blocks improved both latency and physical peaks. All
12 timed fills used a fresh modulation directory with warm vision
and VAE caches, 1,100 conditioning tokens, gathered modulation and
depth two. Each read 85,658,962,496 logical weight bytes. A made
1,208 MPSGraph Q4 calls. B made 1,200 FP32-scale NAX and eight
MPSGraph Q4 calls. The prefetch counter includes queue drain.
The tree sampler can miss short peaks. The DiT physical peak
covers the stage process lifetime.

All timed fills matched the pinned hashes with no swap growth or
detected native overlap. The table payload matched across builds
and the file hash stayed constant within each build. Reopening the
last timed directory per arm returned `hit`, left the file unchanged
and selected indexed modulation with 1,200 NAX calls on both builds.
The hits read 59,516,883,008 logical bytes each.

The [raw data](../benchmarks/results/m5-max-36gb-single-reference-fill-nax-v1.json)
link each edit to its hashes by `identity`. Each `cache_id` names a
private directory. The `prime` cases prepared the conditioning caches.
The first A preparation and the first B disabled-cache control saw
393,216 and 327,680 bytes of swap growth. Both are retained under
`excluded_controls` and repeated cleanly. A used fresh conditioning
directories on the repeat.

- Seed 43 and lettering with 1,185 tokens took the new path. At
  1,186 tokens the fill retained MPSGraph Q4 with depth zero.
- With `--no-modulation-cache` the stage reported `disabled` and
  lazy modulation. Passing a regular file as the cache directory
  produced `write_failed` and left the file unchanged. Both used
  MPSGraph Q4 at depth two. CTest covers `unavailable` separately.
- The two-image fill (teapot then Moka pot), low-memory and 4096²
  controls kept MPSGraph Q4 and depth zero. All outputs matched.
  Both builds passed 37 Release CTests and 162 Python tests.

Promote B for successful single-reference fills only within the
stated bounds. The timing result applies to the 1024² teapot edit
with warm conditioning. A single observation per build with cold
conditioning cannot establish a cold-start improvement.
