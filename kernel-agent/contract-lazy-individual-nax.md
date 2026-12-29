# FP32-scale NAX on lazy edits with individual submissions

2026-12-29 UTC · [#161](https://github.com/phantom5125/onyx-infer/issues/161)
· 445c856 · Apple M5 Max 36 GiB · H3 W4S64

In the [order trial](../benchmarks/results/m5-max-36gb-lazy-adaln-order-v1.json),
A took 27.645 s (22.355 s in DiT) at 1,280 combined tokens.
Its single 1,281-token control took 37.971 s (32.593 s in DiT).
Both the prompt and two dispatch policies changed. Isolate Q4
projection cost at the same prompts and fixed graph depth zero.

## Scope and decision

Measure performance priority, one 32×32 reference grid, 1024²
output, explicit `--no-modulation-cache`, prefetch, zero weight
budget, MPSGraph linears and 1,281–1,536 combined tokens. Compare
1,208 MPSGraph Q4 calls (A) with 1,200 FP32-scale NAX and eight
MPSGraph Q4 calls (B). Preserve individual submissions, lazy
first-step tables, gathered BF16 modulation, scale retention,
85,658,962,496 logical weight bytes, RNG, six dense PDD evaluations
and FP32 VAE. No changes to kernels, buffers, packing or cache I/O.

Test QKV, attention output, FC1 and FC2 at 3,329, 3,456 and 3,584
rows. Require bitwise identical BF16 outputs and finite absolute
error at most `0.05 + 0.005 * abs(expected)` on 96 sampled FP64
dot products per shape using offset-8 W4S64 and BF16 weights
reconstructed from FP32 scales. Require exact reference inputs,
embeddings, noise, latent and PNG on all matched edits. Check
1,280 and 1,537 tokens, seed 43, saves, hits, failed writes,
two references, low-memory, 4096² and text-only. Require Release
CTest and pytest on both arms.

Warm separate vision and VAE caches. Pin incumbent outputs before
comparing fresh unprofiled children with the gallery teapot, seed
777 and identical lettering prompts at each length. Measure wall
through exit including launch and tensor hashing. Warm each arm
per length and rotate ABBA / BAAB / ABBA with 12 repetitions per
operator block and one per edit block. Compare medians of block
medians. Retain and repeat swap growth, native overlap, local
model server activity of at least 0.1 CPU seconds (0.15 at 4K),
or operator, wall or DiT spread above 5% in either arm (max/min
minus one). Require lower operator medians, faster wall and DiT
in every block, median time savings above both spreads and at
most 1% growth in both median physical peaks (sampled tree and
DiT) at 1,281, 1,408 and 1,536 tokens. Keep A on uncertainty.

## Reproduction

Build both arms in Release with an identical Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label individual-nax
for rows in 3329 3456 3584; do
  for op in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$op" "$rows" --paired-exact
  done
done
```

## Episode 1 · 2026-12-29 UTC · PROMOTED

All nine blocks improved both wall time and DiT time. Wall
time fell 4.18–4.57% and sampled process-tree peaks fell
27.44–28.47%. Tree sampling can miss brief peaks. The 1,281-token
edit spent more time waiting for prefetch (2.7 to 55.4 ms).
Wait varied across blocks and can overlap GPU work.

A used 1,208 MPSGraph Q4 calls. B used 1,200 FP32-scale NAX
and eight MPSGraph Q4 calls. Both read 85,658,962,496 logical
weight bytes per timed edit. All 36 timed edits matched the
incumbent conditioning, embeddings, noise, latent and PNG hashes.
These results measure the Q4 change at fixed depth. Shorter
edits through 1,280 tokens still pipeline two blocks.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 37.402 | 35.695 | −4.57% | 0.43% / 0.43% |
| 1,281 | DiT (s) | 32.109 | 30.388 | −5.36% | 0.34% / 0.45% |
| 1,281 | Sampled tree peak (GiB) | 7.700 | 5.508 | −28.47% | 0.47% / 0.23% |
| 1,281 | DiT physical peak (GiB) | 7.731 | 5.562 | −28.06% | 0.32% / 0.71% |
| 1,281 | Prefetch wait (ms) | 2.703 | 55.394 | +1949.27% | 52.98% / 68.36% |
| 1,408 | Full edit (s) | 38.384 | 36.767 | −4.21% | 0.13% / 0.18% |
| 1,408 | DiT (s) | 32.891 | 31.294 | −4.85% | 0.03% / 0.20% |
| 1,408 | Sampled tree peak (GiB) | 7.754 | 5.612 | −27.63% | 0.60% / 1.65% |
| 1,408 | DiT physical peak (GiB) | 7.806 | 5.604 | −28.21% | 0.43% / 0.31% |
| 1,408 | Prefetch wait (ms) | 2.147 | 9.476 | +341.36% | 23.23% / 42.39% |
| 1,536 | Full edit (s) | 39.755 | 38.093 | −4.18% | 0.91% / 0.25% |
| 1,536 | DiT (s) | 34.121 | 32.489 | −4.78% | 1.10% / 0.18% |
| 1,536 | Sampled tree peak (GiB) | 7.866 | 5.708 | −27.44% | 0.55% / 1.49% |
| 1,536 | DiT physical peak (GiB) | 7.867 | 5.710 | −27.42% | 0.00% / 0.96% |
| 1,536 | Prefetch wait (ms) | 2.429 | 2.298 | −5.39% | 57.35% / 188.43% |

All 12 real-weight projection comparisons matched bitwise.
All 1,152 sampled FP64 checks passed. Median operator times
fell 4.38–17.48%. The probes used resident weights. Full edits
used streaming reads with prefetch.

| Rows | Projection | A MPSGraph (ms) | B NAX (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,329 | attn.qkv_proj | 19.816 | 18.781 | −5.22% |
| 3,329 | attn.out_proj | 6.400 | 6.101 | −4.67% |
| 3,329 | mlp.fc1 | 26.239 | 24.847 | −5.31% |
| 3,329 | mlp.fc2 | 13.868 | 11.444 | −17.48% |
| 3,456 | attn.qkv_proj | 20.346 | 19.327 | −5.01% |
| 3,456 | attn.out_proj | 6.561 | 6.246 | −4.80% |
| 3,456 | mlp.fc1 | 26.962 | 25.567 | −5.17% |
| 3,456 | mlp.fc2 | 13.914 | 11.649 | −16.28% |
| 3,584 | attn.qkv_proj | 21.013 | 19.848 | −5.54% |
| 3,584 | attn.out_proj | 6.809 | 6.511 | −4.38% |
| 3,584 | mlp.fc1 | 27.979 | 26.503 | −5.28% |
| 3,584 | mlp.fc2 | 14.345 | 12.108 | −15.59% |

At 1,280 tokens both builds kept NAX at depth two. At 1,537
tokens both kept MPSGraph Q4 with individual submissions. At
1,281 tokens, seed 43 matched across builds and used NAX only
on B. Both successful saves and reopens kept gathered modulation
and MPSGraph Q4. Reopens preserved the full cache file checksum,
inode, size and modification time. Blocked saves, low-memory,
two references and 4096² kept MPSGraph Q4. Text-only kept NAX
at depth two. The policy test covers unavailable caches.

Swap growth forced repeats of one 1,281-token warmup and
six partial blocks (two at 1,281, one at 1,408 and three at
1,536). The low-memory control also ran twice. The raw record retains those samples.
No accepted run showed swap growth or detected native overlap.

All 19 controls matched expected outputs. Separate 1,281-token
profiles showed 2.802 and 45.679 ms of host prefetch wait
during step one in A and B. These two profiles are excluded
from timing comparisons.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-lazy-individual-nax-v1.json)
