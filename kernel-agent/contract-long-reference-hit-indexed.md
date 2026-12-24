# Indexed modulation on longer single-reference hits

2026-12-24 · [#129](https://github.com/phantom5125/onyx-infer/issues/129)
· baseline 06c0282 · M5 Max 36 GiB · H3 W4S64

The [longer hit measurements](../benchmarks/results/m5-max-36gb-long-reference-hit-nax-v1.json)
spent 28.153 of 33.100 s in DiT at 1,186 tokens and 28.837 of
33.892 s at 1,280. Both used gathered modulation and individual
submissions. The 1,185-token control also changed submission depth.
Compare A (gather six expanded tensors) with B (index the compact
table inside both norms and gated residuals) at fixed depth zero.

## Scope and decision

Only change performance-priority hits with one 32×32 reference
grid and 1,186–1,280 combined tokens. Require M5 Max 36 GiB,
1024² output, MPSGraph linears, prefetch and zero weight cache
budget. Preserve NAX, retained scales, dense attention, RNG,
six PDD evaluations, FP32 VAE, successful saves, the 1,185-token
pipeline bound and low-memory behavior. No new runtime buffers,
cache keys, formats or user options.

Require Release CTest and pytest before timing. Compare all BF16
words from both norms and residuals at 3,234, 3,277 and 3,328 rows.
Require exact agreement and lower isolated medians on every shape.
Use the previous hit study's prompts and pinned hashes for all
conditioning, embedding, noise, latent, PNG and table payloads.
Check that hits preserve the original table file. Require 1,200
FP32-scale NAX calls, eight MPSGraph Q4 calls and 59,516,883,008
logical weight bytes per timed hit. Check 1,185, 1,229 and 1,281
tokens, changed seed, successful saves, disabled caching, a failed
save, two references, low-memory and 4096².

Rotate ABBA, BAAB, ABBA with 100 repetitions per probe block and
one per full edit block. Compare medians of three block medians.
Reject swap growth, native overlap and local model server activity
at 0.1 CPU seconds per request (0.15 at 4096²). Repeat on spread
above 5% in either arm for isolated latency, wall time or DiT time
(max/min minus one). Retain all attempts. At both endpoints require
lower wall and DiT time in every block, median gains above the
larger corresponding spread and at most 1% growth in median sampled
tree and DiT lifetime peaks. Keep gathered modulation on uncertainty.

## Reproduction

Use separate Release builds with matching compiled Metal libraries.
Probe blocking execution on deterministic tensors with five label
tokens, 1,026 vision and delimiter tokens, 155, 198 or 249 prompt
tokens, 1,024 reference patches and 1,024 target patches.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-hit-indexed
for rows in 3234 3277 3328; do
  .build/onyx-dit-modulation-probe "$rows"
done
```

Follow the [paired hit procedure](contract-long-reference-hit-nax.md#reproduction)
with the gallery teapot and seed 777. Prime private vision, VAE
and modulation caches per build using the 1,186-token request.
Warm each arm once per endpoint. Use fresh children with wall
time including launch, tensor hashing and exit. Verify the table
checksum, inode and modification time outside the timed interval.

## Episode 1 · 2026-12-24 · PROMOTED

### Blocking norms and residuals

| Rows | A gathered (ms) | B indexed (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,234 | 11.392 | 7.720 | −32.23% |
| 3,277 | 11.518 | 7.837 | −31.95% |
| 3,328 | 11.651 | 7.874 | −32.42% |

All 211,577,856 BF16 words agreed across the three comparisons.
Each sample includes two norms and two gated residuals. Only A
also gathers six expanded tensors. Attention, projections and
weight reads are outside this probe.

### Complete edits

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 33.415 | 32.026 | −4.16% | 0.81% / 0.68% |
| 1,186 | DiT (s) | 28.358 | 26.967 | −4.91% | 0.35% / 0.38% |
| 1,186 | Sampled tree peak (GiB) | 5.201 | 4.986 | −4.13% | 1.37% / 0.31% |
| 1,186 | DiT physical peak (GiB) | 5.259 | 5.044 | −4.10% | 1.84% / 1.54% |
| 1,186 | Prefetch wait (ms) | 0.530 | 0.495 | −6.63% | 4.86% / 23.89% |
| 1,280 | Full edit (s) | 34.138 | 32.665 | −4.31% | 0.09% / 0.26% |
| 1,280 | DiT (s) | 29.012 | 27.537 | −5.08% | 0.07% / 0.10% |
| 1,280 | Sampled tree peak (GiB) | 5.281 | 5.005 | −5.24% | 1.48% / 0.58% |
| 1,280 | DiT physical peak (GiB) | 5.244 | 5.003 | −4.60% | 2.50% / 1.13% |
| 1,280 | Prefetch wait (ms) | 0.543 | 0.484 | −10.88% | 7.79% / 16.25% |

All six accepted blocks reduced wall time, DiT time and both
physical peaks. Both timing gains exceeded the larger spread at
each endpoint. Median prefetch wait including drain was below
1 ms in both arms and too variable for a speed claim.

All 24 accepted edits matched the [pinned hashes](../benchmarks/results/m5-max-36gb-long-reference-hit-nax-v1.json).
Both builds used 1,200 FP32-scale NAX calls, eight MPSGraph Q4
calls and 59,516,883,008 logical weight bytes per hit. Each
build preserved its table file across prompt changes.

Swap grew by 327,680 bytes on A during block two at 1,186 tokens and
block one at 1,280 tokens. Both blocks were repeated in full. The
1,185-token control on B grew swap by 327,680 bytes and was repeated.
No accepted edit had swap growth or detected native overlap.

The 1,229-token and seed-43 checks used indexed modulation on B.
At 1,185 tokens B retained indexed modulation and depth two.
Two references kept indexed modulation at depth zero. Successful
saves at both endpoints retained NAX and gathered modulation.
Disabled caching, a blocked save, 1,281 tokens, low-memory at
1,186 tokens and 4096² used MPSGraph Q4 and gathered modulation.
All controls matched the pinned hashes.

[Raw samples, controls and exclusions](../benchmarks/results/m5-max-36gb-long-reference-hit-indexed-v1.json)
