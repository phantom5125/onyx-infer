# Indexed modulation on longer low-memory hits

2026-12-26 · [#139](https://github.com/phantom5125/onyx-infer/issues/139)
· baseline ca3b07a · Apple M5 Max 36 GiB · H3 W4S64

The [serial hit study](../benchmarks/results/m5-max-36gb-long-serial-hit-v1.json)
spent 32.767 of 41.895 s in DiT at 1,186 tokens and 33.386 of
42.677 s at 1,280. Both hits gathered six expanded BF16 tensors
per block. Compare that path (A) with indexing the same compact
table inside both norms and gated residuals (B).

## Scope and decision

Only change low-memory modulation cache hits at 1,186–1,280
combined tokens. Require a single 32×32 reference grid, 1024²
output, M5 Max 36 GiB, blocking MPSGraph linears, no prefetch
and zero weight cache budget. Preserve serial projection buffer
reuse, dense attention, six PDD evaluations, RNG, bypassed vision
and VAE caches and FP32 VAE. Keep successful saves, shorter prompts,
performance priority, disabled caching and failure paths unchanged.
No new runtime buffers, formats, cache keys or user options.

Require Release CTest and pytest in both arms. Compare all four
BF16 outputs at 3,234, 3,277 and 3,328 rows. Require bitwise
agreement and lower isolated medians at each shape. Check the
pinned conditioning, embedding, noise, latent, PNG and table hashes
from the serial hit study. Require unchanged table checksums,
inodes and modification times across hits. Check depth zero,
1,208 MPSGraph Q4 calls and 65,538,003,008 logical weight bytes
per timed hit. Expect 1,200 main scale reads on separate profiles
of both arms. Check 1,185, 1,229 and 1,281 tokens, seed 43, fills,
disabled caching, a blocked write, two references, performance
priority and 4096².

Rotate ABBA, BAAB, ABBA with 100 repetitions per operator block
and one per edit block. Compare medians of three block medians.
Exclude native overlap, swap growth and local model server
activity at 0.1 CPU seconds per sample (0.15 at 4096²). Retain
all attempts. Repeat timing spread above 5% in either arm for
operator, wall or DiT time (max/min minus one). At each endpoint
require lower wall and DiT times in all blocks with median gains
above the larger corresponding spread. Allow at most 1% median
growth in sampled tree and DiT physical peaks. Keep gathered
modulation on uncertainty.

## Reproduction

Use separate Release builds with identical compiled Metal libraries.
Probe deterministic tensors with five label tokens, 1,026 vision
and delimiter tokens, 155, 198 or 249 prompt tokens and 1,024
patches each for reference and target.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label low-long-index
for rows in 3234 3277 3328; do
  .build/onyx-dit-modulation-probe "$rows"
done
```

Follow the [serial hit procedure](contract-long-serial-hit.md#reproduction)
with seed 777, the gallery teapot and a primed modulation directory
per build. Profile one separate 1,186-token hit per build. Warm
each arm once per endpoint. Use fresh children with wall time
including launch, tensor hashing and exit.

## Episode 1 · 2026-12-26 · PROMOTED

### Blocking norms and residuals

| Rows | A gathered (ms) | B indexed (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,234 | 11.593 | 7.867 | −32.14% |
| 3,277 | 11.501 | 7.459 | −35.14% |
| 3,328 | 11.766 | 7.840 | −33.37% |

All 211,577,856 BF16 words agreed across the three comparisons.
Each sample includes two norms and two gated residuals. Only A
also gathers six expanded tensors. Attention, projections and
weight reads are outside this probe.

### Complete edits

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 41.711 | 40.368 | −3.22% | 0.10% / 0.03% |
| 1,186 | DiT (s) | 32.573 | 31.245 | −4.08% | 0.14% / 0.07% |
| 1,186 | Sampled tree peak (GiB) | 6.074 | 5.865 | −3.45% | 0.24% / 0.03% |
| 1,186 | DiT physical peak (GiB) | 6.146 | 5.819 | −5.32% | 0.73% / 0.84% |
| 1,280 | Full edit (s) | 42.377 | 41.010 | −3.23% | 0.18% / 0.95% |
| 1,280 | DiT (s) | 33.169 | 31.763 | −4.24% | 0.05% / 0.26% |
| 1,280 | Sampled tree peak (GiB) | 6.107 | 5.902 | −3.35% | 0.05% / 0.00% |
| 1,280 | DiT physical peak (GiB) | 6.100 | 5.860 | −3.92% | 1.65% / 0.31% |

All six accepted blocks reduced wall time, DiT time and both
physical peaks. Both timing gains exceeded the larger spread at
each endpoint. All 24 timed hits matched the [pinned hashes](../benchmarks/results/m5-max-36gb-long-serial-hit-v1.json).
Both builds preserved the table checksum, inode and modification
time across hits. Each timed edit used 1,208 MPSGraph Q4 calls,
depth zero and 65,538,003,008 logical weight bytes. Separate
profiles recorded 1,200 main weight and 1,200 main scale reads
per arm. Both arms reused the serial projection buffers.

At 1,280 tokens we repeated the first block after swap grew by 327,680
bytes on B. We also repeated cache priming twice on B after increases
of 327,680 and 655,360 bytes.
No accepted edit had swap growth or detected native overlap.

The midpoint and seed-43 hits used indexed modulation on B.
At 1,185 tokens B kept indexing. Successful saves at both
endpoints kept gathered modulation and serial reuse. Disabled
caching, a blocked write, 1,281 tokens, two references and 4096²
retained scales and gathered modulation. The performance hit
used indexed modulation and NAX at depth two. All controls matched
the pinned hashes.

[Raw samples, controls and exclusions](../benchmarks/results/m5-max-36gb-low-memory-long-hit-indexed-v1.json)
