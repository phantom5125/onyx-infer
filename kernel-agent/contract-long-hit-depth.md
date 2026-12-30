# Two blocks in flight on indexed hits at 1,281–1,536 tokens

2026-12-30 UTC · [#172](https://github.com/phantom5125/onyx-infer/issues/172)
· 857bed1 · Apple M5 Max 36 GiB · H3 W4S64

The [indexed hit comparison](../benchmarks/results/m5-max-36gb-long-hit-indexed-v1.json)
spent 27.785, 28.645 and 29.649 s in DiT out of 32.918, 33.989
and 35.149 s at 1,281, 1,408 and 1,536 combined text and vision
tokens. A single control at 1,280 tokens took 25.173 s at depth
two. That request also changed the prompt. Compare both depths
on identical inputs and measure the extra memory.

## Scope and decision

Compare individual submissions (A) with two DiT blocks in flight
and a drain before the final layer (B). Restrict the change to
modulation cache hits with performance priority, M5 Max 36 GiB,
1024² output, one 32×32 reference grid, 1,281–1,536 combined
tokens, MPSGraph linears, prefetch and zero weight cache budget.
Keep indexed BF16 modulation, retained scales, 1,200 FP32-scale
NAX and eight MPSGraph Q4 calls, 59,516,883,008 logical weight
bytes, six dense PDD evaluations, RNG and FP32 VAE. Reuse the
existing graph queue. Keep saves, disabled caching and fallback
paths unchanged. No new kernels, buffers, flags or cache formats.

Use the [shorter indexed hit limits](contract-long-reference-depth.md#scope-and-decision).
Remeasure the 1,280-token control at depth two on both builds.
At each changed length, cap each B median physical peak (sampled
process tree and DiT lifetime) at 6.75 GiB and 105% of the
corresponding B control median. Report both peaks relative to A
at the same length. Apply the gates to the entire proposed range.

Require Release CTest and pytest on both builds. At 3,329, 3,456
and 3,584 rows verify all eight BF16 outputs from two dependent
modulation blocks against synchronous gathers. Use distinct tables
and single-reference tags, carry the first residual forward and
wait for the final batch. Record isolated timings for attribution.
Require pinned conditioning, embeddings, noise, latent, PNG and
table payload hashes. Each hit must preserve the file checksum,
inode, size and modification time. Cover 1,537 tokens, seed 43,
saves, disabled caching, failed writes, two references, low-memory,
text-only and 4096².

After matched warmups, rotate ABBA / BAAB / ABBA with 100
repetitions per probe block and one per edit block. Measure
fresh unprofiled processes including launch, tensor hashing and
exit. Retain and repeat swap growth, native overlap, model
service activity of at least 0.1 CPU seconds per request (0.15
at 4096²) or operator, wall or DiT spread above 5% within either
arm (max/min minus one). Compare medians of three block medians.
Require lower wall and DiT times in every block and median gains
above both spreads at each changed length. Record prefetch waits.
Keep individual submissions on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-hit-depth
for rows in 3329 3456 3584; do
  .build/onyx-dit-modulation-probe "$rows" --indexed-depth
done
```

Follow the [matched hit procedure](contract-long-hit-q4.md#reproduction)
with the [pinned lettering prompts](../benchmarks/results/m5-max-36gb-long-hit-indexed-v1.json),
gallery teapot and seed 777. Prime separate vision, VAE and
modulation caches with a successful save at 1,281 tokens per arm.
Reuse the table across prompts. Check file integrity outside the
timed interval. Compare the payload across builds since the key
depends on the native binary.

## Episode 1 · 2026-12-30 UTC · PROMOTED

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

| Tokens | Metric | A individual | B depth two | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 33.128 | 25.583 | −22.78% | 0.11% / 0.06% |
| 1,281 | DiT (s) | 27.979 | 20.415 | −27.04% | 0.17% / 0.09% |
| 1,281 | Sampled tree peak (GiB) | 5.016 | 6.374 | +27.07% | 0.31% / 1.04% |
| 1,281 | DiT physical peak (GiB) | 5.022 | 6.354 | +26.53% | 2.58% / 0.96% |
| 1,281 | Prefetch wait (ms) | 0.509 | 51.970 | +51.462 ms | 13.32% / 8.27% |
| 1,408 | Full edit (s) | 34.099 | 26.320 | −22.81% | 0.14% / 0.40% |
| 1,408 | DiT (s) | 28.762 | 20.970 | −27.09% | 0.20% / 0.13% |
| 1,408 | Sampled tree peak (GiB) | 5.067 | 6.449 | +27.28% | 0.46% / 0.36% |
| 1,408 | DiT physical peak (GiB) | 5.061 | 6.426 | +26.98% | 1.16% / 0.29% |
| 1,408 | Prefetch wait (ms) | 0.604 | 50.092 | +49.488 ms | 14.07% / 13.03% |
| 1,536 | Full edit (s) | 35.296 | 27.314 | −22.62% | 0.12% / 0.12% |
| 1,536 | DiT (s) | 29.806 | 21.824 | −26.78% | 0.04% / 0.13% |
| 1,536 | Sampled tree peak (GiB) | 5.109 | 6.550 | +28.20% | 0.27% / 0.53% |
| 1,536 | DiT physical peak (GiB) | 5.128 | 6.519 | +27.11% | 0.90% / 0.38% |
| 1,536 | Prefetch wait (ms) | 0.562 | 50.784 | +50.222 ms | 2.02% / 3.56% |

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

The paired probe checked two dependent blocks with different
tables. Both submission depths matched synchronous gathers for
all eight BF16 outputs, including the final residual after the
drain. Isolated time fell 29.62–30.94%. These measurements
cover indexed norms and gated residuals on deterministic tensors
with single-reference tags. They exclude attention, projections
and weight streaming.

| Rows | A individual (ms) | B depth two (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,329 | 10.644 | 7.492 | −29.62% |
| 3,456 | 11.158 | 7.706 | −30.94% |
| 3,584 | 11.525 | 8.010 | −30.50% |

All 19 additional controls matched the pinned outputs. Seed
43 gave identical results on A and B at 1,281 tokens, with
depth zero and two respectively. Both builds used gathered
MPSGraph Q4 at depth zero for 1,537-token hits, successful
saves at 1,281 and 1,536, and blocked writes at 1,281. With caching disabled at
1,281 both used gathered NAX at depth two. Text-only also kept
NAX at depth two. The candidate kept indexed NAX at depth zero
on the two-reference hit and gathered MPSGraph Q4 at depth
zero on low-memory and 4096² hits. Policy tests cover unavailable
caches.

Swap growth required repeating five timing blocks (two at
1,280 and one at each changed length) and two A cache fills
at 1,281. The largest increase was 202,047,488 bytes during
the first A fill. The raw record retains the excluded samples.
No accepted request had swap growth or detected native overlap.

Two separate 1,281-token profiles recorded 0.262 and 0.232 ms
of first-step host prefetch wait on A and B. Across steps
two through six the waits summed to 0.206 ms on A and
49.364 ms on B. Both profiles were excluded from the timing
comparison.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-hit-depth-v1.json)
