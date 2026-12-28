# FP32-scale NAX for short lazy single-reference edits

2026-12-28 UTC · [#155](https://github.com/phantom5125/onyx-infer/issues/155)
· 8b8411d · Apple M5 Max 36 GiB · H3 W4S64

The [previous controls](../benchmarks/results/m5-max-36gb-lazy-reference-nax-v1.json)
at 1,185 tokens took 30.299 and 30.260 s with sampled process-tree
peaks of 10.337 and 10.348 GiB. Both used two blocks in flight
and MPSGraph Q4. The 1,186-token path differs in both projection
choice and submission depth. Test projection choice alone.

## Scope and decision

Compare A (MPSGraph Q4) with B (existing staged FP32-scale NAX
for eligible block projections). Require performance priority,
explicit `--no-modulation-cache`, MPSGraph linears, prefetch, zero
weight budget, one 32×32 reference grid, 1024² output and up to
1,185 combined text and vision tokens. Keep depth two, lazy
table production, gathered BF16 modulation, retained scales,
six dense PDD evaluations, RNG and FP32 VAE. No new buffers,
cache paths or options. Preserve the longer path.

Require Release CTest and pytest. Check block-zero QKV, attention
output, FC1 and FC2 at 3,148 and 3,233 rows. Require lower
isolated medians, identical BF16 words and 96 finite FP64 checks
per shape with absolute error at most `0.05 + 0.005 * abs(expected)`
using BF16-rounded W4S64 weights and FP32 scales. Check 1,208
MPSGraph Q4 calls on A against 1,200 NAX and eight MPSGraph
calls on B with 85,658,962,496 logical weight bytes on both.
Profile first-step prefetch wait separately.

Verify exact pinned conditioning, embeddings, noise, latent
and PNG hashes. Check seed 43, a midpoint pinned on A before
running B, 1,186 and 1,281 tokens, two references, 4096², cache
hits, successful and failed saves, low-memory and text-only.
Time the [1,100-token teapot and 1,185-token lettering requests](../benchmarks/results/m5-max-36gb-disabled-reference-indexed-v1.json)
with seeds 42 and 777 respectively, the gallery teapot and warm
private vision and VAE caches per arm. Include launch, tensor
hashing and exit in fresh unprofiled children.

Warm both arms at each length. Rotate ABBA, BAAB, ABBA with
12 repetitions per operator block and one per edit block. Use
medians of block medians. Retain exclusions and repeat swap
growth, native overlap, local model server activity of at least
0.1 CPU seconds (0.15 at 4K) or more than 5% operator, wall
or DiT block-median spread within either arm (max/min minus one).
Require lower wall and DiT times in every block with gains above
both arm spreads, and lower median sampled tree and DiT physical
peaks at both lengths. Keep MPSGraph on uncertainty.

## Reproduction

Build separate Release binaries with an identical Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label short-lazy-nax
for rows in 3148 3233; do
  for op in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$op" "$rows" --paired-exact
  done
done
```

## Episode 1 · 2026-12-28 UTC · PROMOTED

Wall time fell 10.80% and 10.53% at 1,100 and 1,185 tokens.
Sampled tree peaks fell 34.90% and 34.58%. Both lengths improved
wall and DiT time in all three interleaved blocks with median
gains above both arm spreads. Sampling can miss brief peaks.
All 24 timed edits matched the pinned tensors and PNGs.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,100 | Full edit (s) | 29.722 | 26.513 | −10.80% | 0.13% / 0.23% |
| 1,100 | DiT (s) | 24.700 | 21.476 | −13.05% | 0.18% / 0.17% |
| 1,100 | Sampled tree peak (GiB) | 10.298 | 6.704 | −34.90% | 0.50% / 0.34% |
| 1,100 | DiT physical peak (GiB) | 10.255 | 6.656 | −35.09% | 0.68% / 0.11% |
| 1,100 | Prefetch wait (ms) | 790.347 | 1403.016 | +77.52% | 14.51% / 2.72% |
| 1,185 | Full edit (s) | 30.225 | 27.042 | −10.53% | 0.36% / 0.24% |
| 1,185 | DiT (s) | 25.080 | 21.910 | −12.64% | 0.08% / 0.05% |
| 1,185 | Sampled tree peak (GiB) | 10.343 | 6.766 | −34.58% | 0.09% / 0.18% |
| 1,185 | DiT physical peak (GiB) | 10.307 | 6.721 | −34.79% | 0.36% / 0.28% |
| 1,185 | Prefetch wait (ms) | 656.018 | 1300.437 | +98.23% | 4.18% / 1.02% |

Each timed edit read 85,658,962,496 logical weight bytes with
retained scales. Of 1,208 MPSGraph Q4 calls, 1,200 moved to
NAX and eight stayed on MPSGraph.

Median host prefetch wait grew by 0.613 and 0.644 s. These waits
can overlap GPU execution and are included in DiT time. Separate
1,185-token profiles attributed 592.230 of 668.966 ms on A and
1,290.403 of 1,374.013 ms on B to step one. Wait spread is diagnostic.

Swap growth on B interrupted the first 1,100-token block
(+1,507,328 bytes). We retained the three partial samples and
repeated the entire block. The B conditioning prime and midpoint
control were repeated after increases of 150,274,048 and 65,536
bytes respectively. No accepted edit had swap growth or detected
native overlap.

The isolated resident projections produced identical BF16 outputs
at all eight shapes and passed all 768 FP64 spot checks. These
timings exclude weight streaming.

| Rows | Projection | A MPSGraph (ms) | B NAX (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,148 | attn.qkv_proj | 18.525 | 17.588 | −5.06% |
| 3,148 | attn.out_proj | 6.106 | 5.774 | −5.45% |
| 3,148 | mlp.fc1 | 24.717 | 23.398 | −5.34% |
| 3,148 | mlp.fc2 | 13.219 | 10.807 | −18.25% |
| 3,233 | attn.qkv_proj | 19.077 | 18.053 | −5.37% |
| 3,233 | attn.out_proj | 6.247 | 5.929 | −5.08% |
| 3,233 | mlp.fc1 | 25.292 | 23.972 | −5.22% |
| 3,233 | mlp.fc2 | 13.246 | 11.055 | −16.54% |

All 21 controls passed. We pinned the new 1,142-token midpoint
on A before running B. It and the 1,100-token seed-43 edit used
NAX at depth two on B. At 1,186 tokens both arms kept NAX at
depth one. At 1,281 tokens, with two references and at 4096²,
MPSGraph Q4 ran at depth zero. The low-memory control kept serial
MPSGraph Q4 with indexed modulation. Text-only kept depth two.

At 1,185 tokens saves and reopens kept NAX at depth two and
preserved the table payload. Reopens preserved the full file
checksum, inode, size and modification time. Blocked writes kept
MPSGraph Q4 at depth two. Policy tests cover unavailable caches.

[Prompts, identities, samples and exclusions](../benchmarks/results/m5-max-36gb-short-lazy-nax-v1.json)
