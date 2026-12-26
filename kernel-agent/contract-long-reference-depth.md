# Two-block submission on longer single-reference hits

2026-12-25 · [#133](https://github.com/phantom5125/onyx-infer/issues/133)
· baseline 0c3296b · M5 Max 36 GiB · H3 W4S64

The [indexed hit study](../benchmarks/results/m5-max-36gb-long-reference-hit-indexed-v1.json)
spent 26.967 of 32.026 s in DiT at 1,186 tokens and 27.537 of
32.665 s at 1,280 with individual submissions. Compare the same
requests with individual submissions (A) and two blocks in flight
(B). Use 1,185 tokens at depth two in both builds as a memory
control. The control changes prompt length and cannot establish
the latency effect.

## Scope and decision

Only change performance-priority modulation cache hits with one
32×32 reference grid and 1,186–1,280 combined tokens. Require M5
Max 36 GiB, 1024² output, MPSGraph linears, prefetch and zero
weight cache budget. Preserve indexed BF16 modulation, FP32-scale
NAX, retained scales, dense attention, RNG, six PDD evaluations
and FP32 VAE. Reuse the existing graph queue and buffers. No new
cache keys, formats or user options.

Before timing, cap each median physical peak on B (sampled tree
and DiT lifetime) at **6.75 GiB** and **105% of the corresponding
1,185-token B median**. The previous short control sampled 6.291
GiB. The longest sequence grows from 3,233 to 3,328 rows (+2.94%).
Allow about two more percentage points for allocation variability.
Report the memory cost against A separately. This is a performance
tradeoff, with no change to low-memory mode.

Require Release CTest and pytest before timing. Compare eight BF16
outputs across two dependent blocks against synchronous gathers,
including the drain after the second block. Require exact equality
and report isolated timing for attribution. Verify pinned conditioning,
embedding, noise, latent, PNG and table hashes, table file identity,
actual depth, 1,200 NAX calls, eight MPSGraph Q4 calls and
59,516,883,008 logical weight bytes per timed hit. Check 1,229 and
1,281 tokens, changed seed, successful saves, disabled caching,
a failed save, two references, low-memory and 4096².

Rotate ABBA, BAAB, ABBA with 100 repetitions per probe block and
one per edit block. Compare medians of three block medians. Reject
swap growth, native overlap and local model server activity at
0.1 CPU seconds per request (0.15 at 4096²). Repeat on spread
above 5% in either arm for isolated latency, wall time or DiT time
(max/min minus one). Retain all attempts. At both long endpoints
require lower wall and DiT time in every block and median gains
above the larger corresponding spread. Keep individual submissions
if timing, memory or correctness gates fail.

## Reproduction

Use separate Release builds with identical compiled Metal libraries.
Probe deterministic tensors with five label tokens, 1,026 vision
and delimiter tokens, 155, 198 or 249 prompt tokens and 1,024
patches each for reference and target.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-depth
for rows in 3234 3277 3328; do
  .build/onyx-dit-modulation-probe "$rows" --indexed-depth
done
```

Follow the [paired hit procedure](contract-long-reference-hit-nax.md#reproduction)
with the gallery teapot and seed 777. Prime private vision, VAE
and modulation caches per build using the 1,186-token request.
Warm each arm once per length. Use fresh children with wall time
including launch, tensor hashing and exit. Verify table checksum,
inode and modification time outside the timed interval.

## Episode 1 · 2026-12-25 · PROMOTED

### Two dependent modulation blocks

| Rows | A individual (ms) | B depth two (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,234 | 9.972 | 6.916 | −30.65% |
| 3,277 | 9.675 | 6.761 | −30.12% |
| 3,328 | 9.838 | 6.846 | −30.41% |

Each indexed variant matched 423,155,712 BF16 words across three
shapes against synchronous gathers. The second block consumes the
first block's residual with a different table. B commits each batch
on the same queue before waiting on its predecessor. The probe drains
the second batch before comparing all eight outputs. In full edits
the last batch drains before the target slice on each PDD step.
The probe excludes attention, projections and weight streaming.

### Complete edits

Both builds used depth two at 1,185 tokens. At the two longer
lengths A used individual submissions and B used depth two.

| Tokens | Metric | A | B | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,185 | Full edit (s) | 24.631 | 24.641 | +0.04% | 0.19% / 0.07% |
| 1,185 | DiT (s) | 19.663 | 19.653 | −0.05% | 0.18% / 0.04% |
| 1,185 | Sampled tree peak (GiB) | 6.298 | 6.301 | +0.06% | 0.21% / 0.89% |
| 1,185 | DiT physical peak (GiB) | 6.273 | 6.274 | +0.02% | 0.49% / 1.58% |
| 1,185 | Prefetch wait (ms) | 46.431 | 52.295 | +12.63% | 4.10% / 17.81% |
| 1,186 | Full edit (s) | 32.099 | 24.755 | −22.88% | 0.20% / 0.44% |
| 1,186 | DiT (s) | 27.049 | 19.672 | −27.27% | 0.18% / 0.13% |
| 1,186 | Sampled tree peak (GiB) | 4.982 | 6.289 | +26.24% | 0.27% / 1.31% |
| 1,186 | DiT physical peak (GiB) | 5.036 | 6.313 | +25.34% | 1.90% / 1.22% |
| 1,186 | Prefetch wait (ms) | 0.526 | 46.714 | +8772.87% | 14.72% / 2.03% |
| 1,280 | Full edit (s) | 32.694 | 25.266 | −22.72% | 0.10% / 0.46% |
| 1,280 | DiT (s) | 27.613 | 20.089 | −27.25% | 0.09% / 0.24% |
| 1,280 | Sampled tree peak (GiB) | 5.006 | 6.358 | +27.01% | 0.06% / 0.33% |
| 1,280 | DiT physical peak (GiB) | 5.013 | 6.338 | +26.43% | 0.38% / 0.31% |
| 1,280 | Prefetch wait (ms) | 0.513 | 46.546 | +8978.48% | 15.81% / 5.11% |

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

All 36 timed edits matched the [pinned hashes](../benchmarks/results/m5-max-36gb-long-reference-hit-indexed-v1.json).
Both builds preserved the original table checksum, inode and
modification time across hits.

Swap grew during five blocks. We repeated block three at 1,185 tokens
(B +524,288 bytes), block one at 1,186 (A +1,441,792), block one at
1,280 (A +393,216) and block three at 1,280 twice (B +30,736,384 and
+327,680). The 1,280-token fill control on B grew swap by 327,680
bytes and was repeated. No accepted edit had swap growth or detected
native overlap. System swap changes cannot be attributed to a single
process.

At 1,229 tokens and on seed 43, A used depth zero and B used two.
Two references retained indexed modulation at depth zero. Successful
saves at both endpoints kept NAX and gathered modulation at depth
zero. Disabled caching, a blocked save, 1,281 tokens, low-memory at
1,186 tokens and 4096² used MPSGraph Q4 and gathered modulation at
depth zero. All controls matched the pinned hashes.

[Raw samples, controls and exclusions](../benchmarks/results/m5-max-36gb-long-reference-depth-v1.json)
