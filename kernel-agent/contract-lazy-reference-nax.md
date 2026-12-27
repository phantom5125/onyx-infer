# FP32-scale NAX for lazy single-reference edits

2026-12-27 UTC · [#150](https://github.com/phantom5125/onyx-infer/issues/150)
· f078de9 · Apple M5 Max 36 GiB · H3 W4S64

[One-block submission](../benchmarks/results/m5-max-36gb-lazy-reference-block-v1.json)
spent 27.245 of 32.464 s in DiT at 1,186 tokens and 27.686 of
32.967 s at 1,280. A separate 1,186-token profile measured
845.9 ms of prefetch wait in step one. Faster projections could
expose more wait.

## Scope and gates

Change only eligible projections on the blocking one-block path.
Require performance priority, MPSGraph linears, prefetch, zero
weight budget, 1024² output, one 32×32 reference, 1,186–1,280
combined tokens and explicit `--no-modulation-cache`. Preserve the
lazy first step, retained scales, gathered modulation, six dense
PDD evaluations, RNG, FP32 VAE and packed weights. No new buffers.
Check 1,208 MPSGraph Q4 calls on A against 1,200 staged FP32-scale
NAX calls plus eight MPSGraph calls on B. Both must read
85,658,962,496 logical weight bytes. Profile step waits separately.

Require identical BF16 outputs for QKV, attention output, FC1 and
FC2 at each row count, lower paired medians and finite absolute
error at most `0.05 + 0.005 * abs(expected)` on 96 FP64 dot
products per shape using BF16 weights reconstructed from FP32
scales and offset-8 W4S64. Require exact conditioning, embedding,
noise, latent and PNG hashes. Check both endpoints, 1,185, 1,229
and 1,281 tokens, seed 43, saves and reopens, write failures,
low-memory, two references, text-only and 4096².

Use fresh children and warm private vision and VAE caches per arm.
Warm each arm at each endpoint with seed 777, the gallery teapot
and the [lettering prompts](../benchmarks/results/m5-max-36gb-long-reference-fill-depth-v1.json).
Measure launch through exit including tensor hashing. Rotate ABBA,
BAAB, ABBA with one edit or 12 operator repetitions per block.
Retain and repeat swap growth, native overlap, model server CPU
time of at least 0.1 s (0.15 at 4K) and operator, wall or DiT
block-median spread above 5% (max/min minus one per arm).
Require faster unprofiled wall and DiT in every block at both
endpoints, median gains above both arm spreads and at most 1%
growth in each median physical peak (sampled tree and DiT).
Keep MPSGraph on uncertainty.

## Reproduction

Build both arms in Release. Require CTest and pytest to pass.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label lazy-nax
for rows in 3234 3277 3328; do
  for op in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$op" "$rows" --paired-exact
  done
done
```

## Episode 1 · 2026-12-27 UTC · PROMOTED

Both endpoints reduced wall time and DiT time in all three
interleaved blocks. Both median gains exceeded the larger arm
spread. Both physical peaks fell by about a third. The two
seed-777 lettering prompts used one gallery teapot with warm
vision and VAE caches. Each edit read 85,658,962,496 logical
weight bytes. Of 1,208 Q4 calls, 1,200 moved to NAX and eight
stayed on MPSGraph.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 32.104 | 29.410 | −8.39% | 0.54% / 0.24% |
| 1,186 | DiT (s) | 26.876 | 24.190 | −10.00% | 0.71% / 0.08% |
| 1,186 | Sampled tree peak (GiB) | 8.610 | 5.756 | −33.15% | 0.46% / 0.40% |
| 1,186 | DiT physical peak (GiB) | 8.631 | 5.742 | −33.47% | 0.54% / 0.27% |
| 1,186 | Prefetch wait (ms) | 875.994 | 1255.390 | +43.31% | 6.71% / 1.46% |
| 1,280 | Full edit (s) | 32.695 | 29.889 | −8.58% | 0.50% / 0.32% |
| 1,280 | DiT (s) | 27.358 | 24.615 | −10.03% | 0.11% / 0.21% |
| 1,280 | Sampled tree peak (GiB) | 8.709 | 5.816 | −33.22% | 0.40% / 1.56% |
| 1,280 | DiT physical peak (GiB) | 8.688 | 5.807 | −33.16% | 0.08% / 0.04% |
| 1,280 | Prefetch wait (ms) | 801.631 | 1180.209 | +47.23% | 6.84% / 3.17% |

Median prefetch wait increased by about 0.38 s at each endpoint.
It is already included in DiT time. Host waits can overlap GPU work.
Separate 1,186-token profiles attributed 832.025 of 833.268 ms
on A and 1,268.730 of 1,270.685 ms on B to step one.
Wait spread is diagnostic. The tree sampler may miss short peaks.

Swap growth interrupted block two at 1,186 tokens twice
(+25,886,720 bytes on A and +18,350,080 on B). At 1,280 tokens
the A warmup and the start of block three each saw +327,680 bytes.
We repeated each affected block or warmup.
We also repeated these controls after swap growth.

- A, initial cache fill (+391,118,848 bytes)
- B, 1,229-token edit (+589,824 bytes)

No accepted sample had swap growth or detected native overlap.
All 12 isolated projection shapes produced bitwise identical
BF16 outputs and passed 1,152 FP64 spot checks in total. Timings
below use resident projections and exclude weight streaming.

| Rows | Projection | A MPSGraph (ms) | B NAX (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,234 | attn.qkv_proj | 18.941 | 17.863 | −5.69% |
| 3,234 | attn.out_proj | 6.244 | 5.933 | −4.99% |
| 3,234 | mlp.fc1 | 25.139 | 23.702 | −5.71% |
| 3,234 | mlp.fc2 | 13.276 | 10.998 | −17.16% |
| 3,277 | attn.qkv_proj | 19.105 | 18.130 | −5.10% |
| 3,277 | attn.out_proj | 6.352 | 6.007 | −5.43% |
| 3,277 | mlp.fc1 | 25.570 | 24.069 | −5.87% |
| 3,277 | mlp.fc2 | 13.655 | 11.124 | −18.53% |
| 3,328 | attn.qkv_proj | 19.337 | 18.192 | −5.92% |
| 3,328 | attn.out_proj | 6.363 | 6.076 | −4.51% |
| 3,328 | mlp.fc1 | 25.701 | 24.225 | −5.74% |
| 3,328 | mlp.fc2 | 13.517 | 11.188 | −17.23% |

The 24 accepted timed edits matched pinned tensor and image hashes.
All 21 controls passed. The 1,229-token and seed-43 controls used
NAX at depth one on B. With caching disabled, 1,185 tokens kept
MPSGraph at depth two. At 1,281 tokens, on a failed write, in
low-memory mode, at 4096² and with two references, depth stayed
zero. Successful fills and reopens kept NAX at depth two and
preserved the table payload. Reopens preserved the complete file
hash, size, inode and modification time. Text-only kept depth two.
Policy tests also cover unavailable caches and other grid shapes.

[Raw timings, profiles, identities and exclusions](../benchmarks/results/m5-max-36gb-lazy-reference-nax-v1.json)
