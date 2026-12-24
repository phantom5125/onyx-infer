# Single-reference NAX hits above the pipeline limit

2026-12-24 · [#125](https://github.com/phantom5125/onyx-infer/issues/125)
· baseline bdec836 · Apple M5 Max 36 GiB · H3 W4S64

In the [previous fill experiment](../benchmarks/results/m5-max-36gb-long-reference-fill-nax-v1.json)
one hit at 1,186 tokens took 35.528 s including 30.489 s in DiT.
At 1,280 the corresponding times were 36.170 and 31.037 s. Both
ran 1,208 MPSGraph Q4 projections. Compare A (current path) with B
(existing FP32-scale NAX on the 1,200 eligible projections) on
matched hits. A fresh save reads an extra 26,142,079,488 logical
weight bytes and has a separate timing profile.

## Scope and decision

Change hits only for one 32×32 reference grid with 1,186–1,280
combined tokens. Keep the performance priority, M5 Max 36 GiB,
1024² output, MPSGraph backend, prefetch and zero weight cache
budget requirements. Keep gathered modulation, depth zero,
retained scales, dense attention, six PDD evaluations, RNG, FP32
VAE, cache keys and weight format. No new buffers or user options.
Preserve successful saves and the 1,185-token bounds on pipelining,
indexed single-reference hits and low-memory buffer reuse.

Require Release CTest and pytest on both builds. Check block-zero
QKV, attention output, FC1 and FC2 at 3,234, 3,277 and 3,328 rows.
Require real NAX dispatch, lower medians and identical BF16 words
at every shape. Check 96 FP64 dot products per shape with W4S64
zero point 8, original FP32 scales and BF16-rounded weights. Require
finite error at most `0.05 + 0.005 * abs(expected)`.

Time both endpoints with the exact prompts from the fill experiment.
Use one gallery teapot, seed 777 and warmed vision and VAE caches.
Require the pinned conditioning, embedding, noise, latent, PNG and
table payload hashes, unchanged cache files and 59,516,883,008
logical DiT weight bytes on each hit. Check the middle prompt at
1,229 tokens, seed 43, both neighboring lengths, two references,
4096², low-memory, successful saves, disabled caching and a blocked
save. Exclude activity by the local model server at 0.1 CPU seconds
per request (0.15 for the longer 4096² control).

Rotate ABBA, BAAB, ABBA with 12 repetitions per order for each probe
and one for each timed edit series. Compare medians of the three
block medians. Exclude swap growth and overlap. Repeat on operator,
wall or DiT timing spread over 5% (max/min minus one per arm).
Retain exclusions. At each endpoint require lower wall and DiT time
in every block, median gains above the larger corresponding spread
and at most 1% growth in median sampled tree and DiT lifetime peaks.
Keep A on uncertainty.

## Reproduction

Build both revisions separately in Release mode with the same
compiled Metal library. Run the paired probes from B.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-hit-nax
for rows in 3234 3277 3328; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-exact
  done
done
```

Use the [fill procedure](contract-long-reference-fill-nax.md#reproduction)
with one private modulation directory per build. Prime each build
with a successful 1,186-token save. Keep that table across prompt
changes and verify its SHA-256, inode and modification time before
and after hits. Warm up once per arm per endpoint. Use a fresh child
per request. Include child launch, tensor hashes and exit in wall
time. Check full-file integrity outside the timed interval.

## Episode 1 · 2026-12-24 · PROMOTED

### Resident projections

| Rows | Projection (N × K) | A (ms) | B (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,234 | QKV (21504 × 5376) | 18.918 | 17.823 | −5.79% |
| 3,234 | Attention output (5376 × 7168) | 6.251 | 5.863 | −6.20% |
| 3,234 | FC1 (28672 × 5376) | 25.416 | 23.797 | −6.37% |
| 3,234 | FC2 (5376 × 14336) | 13.283 | 10.999 | −17.20% |
| 3,277 | QKV (21504 × 5376) | 19.144 | 18.130 | −5.30% |
| 3,277 | Attention output (5376 × 7168) | 6.356 | 5.908 | −7.06% |
| 3,277 | FC1 (28672 × 5376) | 25.246 | 23.928 | −5.22% |
| 3,277 | FC2 (5376 × 14336) | 13.672 | 11.187 | −18.17% |
| 3,328 | QKV (21504 × 5376) | 19.409 | 18.305 | −5.69% |
| 3,328 | Attention output (5376 × 7168) | 6.365 | 5.970 | −6.20% |
| 3,328 | FC1 (28672 × 5376) | 25.677 | 24.144 | −5.97% |
| 3,328 | FC2 (5376 × 14336) | 13.518 | 11.247 | −16.80% |

All 599,470,592 BF16 words agreed. All 1,152 sampled FP64 checks
passed with maximum absolute error 0.114665. Each probe made 77
NAX calls including verification and warmup. The resident probes
exclude weight streaming and cache lookup.

### Complete cache hits

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 35.201 | 33.100 | −5.97% | 0.77% / 0.56% |
| 1,186 | DiT (s) | 30.254 | 28.153 | −6.95% | 1.18% / 0.30% |
| 1,186 | Sampled tree peak (GiB) | 7.330 | 5.165 | −29.54% | 0.61% / 1.03% |
| 1,186 | DiT physical peak (GiB) | 7.410 | 5.219 | −29.56% | 0.95% / 3.71% |
| 1,186 | Prefetch wait (ms) | 0.468 | 0.518 | +10.68% | 5.41% / 12.93% |
| 1,280 | Full edit (s) | 36.037 | 33.892 | −5.95% | 0.43% / 0.21% |
| 1,280 | DiT (s) | 30.981 | 28.837 | −6.92% | 0.45% / 0.12% |
| 1,280 | Sampled tree peak (GiB) | 7.396 | 5.207 | −29.59% | 0.23% / 0.98% |
| 1,280 | DiT physical peak (GiB) | 7.377 | 5.226 | −29.15% | 0.85% / 0.09% |
| 1,280 | Prefetch wait (ms) | 0.515 | 0.479 | −7.07% | 3.22% / 18.89% |

All six blocks reduced wall time, DiT time and both memory peaks.
Both timing gains at each endpoint exceeded the larger spread.
Prefetch wait was below 1 ms at the median and varied across
blocks. It includes drain time and carries no improvement claim.

All 24 timed edits matched the [pinned identities](../benchmarks/results/m5-max-36gb-long-reference-fill-nax-v1.json).
Each B hit used 1,200 NAX calls plus eight MPSGraph Q4 calls.
A used 1,208 MPSGraph Q4 calls. Both read 59,516,883,008 logical
weight bytes across all six DiT evaluations. Neither
build rewrote its table. The payload digest matched across builds.
The full-file digest is specific to each executable.

The first 1,186-token A warmup grew swap by 327,680 bytes and was
repeated. The first A sample in block three at that length grew swap
by 393,216 bytes. The entire block was restarted. The first
1,280-token B fill control grew swap by 9,764,864 bytes and was
repeated.
No accepted timed edit had swap growth or detected native overlap.

The 1,229-token and seed-43 checks used the new path on B.
At 1,185 tokens B retained indexed modulation at depth two. Two
references kept indexed modulation at depth zero. Successful saves
at both endpoints still used NAX with gathered modulation. Disabled
caching, a blocked write, 1,281 tokens, low-memory at 1,186 tokens
and 4096² used MPSGraph Q4. All controls matched the pinned hashes.

[Raw samples, controls and exclusions](../benchmarks/results/m5-max-36gb-long-reference-hit-nax-v1.json)
