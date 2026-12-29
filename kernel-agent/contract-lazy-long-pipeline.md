# Two blocks in flight on long lazy NAX edits

2026-12-29 UTC · [#166](https://github.com/phantom5125/onyx-infer/issues/166)
· b551239 · Apple M5 Max 36 GiB · H3 W4S64

With [one blocking submission per block](../benchmarks/results/m5-max-36gb-lazy-long-block-v1.json),
DiT took 24.944, 25.444 and 26.238 s at 1,281, 1,408 and
1,536 combined tokens. Wall medians were 30.300, 30.966 and
31.916 s. Sampled process-tree peaks were 5.855, 5.865 and
6.003 GiB. The 1,280-token control ran at depth two with a
6.856 GiB peak and took 22.260 s in DiT on a different prompt.

## Scope and gates

Compare a blocking wait after each block (A) with two blocks
in flight and a drain before the final layer (B). Keep one
submission per block. Limit B to performance
priority on M5 Max 36 GiB, H3 W4S64, 1024² output, one 32×32
reference grid, 1,281–1,536 combined tokens, explicit
`--no-modulation-cache`, MPSGraph linears, prefetch and zero
weight cache budget. Preserve the lazy table order, gathered BF16
modulation, retained scales, 1,200 FP32-scale NAX calls, eight
MPSGraph Q4 calls and 85,658,962,496 logical bytes per edit. Keep
six dense PDD evaluations, RNG and FP32 VAE. No new buffers,
kernels, cache formats or runtime options.

Require Release CTest and pytest. Check all eight BF16 outputs of
two dependent modulation blocks against synchronous execution at
3,329, 3,456 and 3,584 rows. Carry the first residual forward,
use distinct tables and wait for the last batch. These isolated
timings exclude projections, attention and weight streaming.
Require exact pinned conditioning, embeddings, noise, latent and
PNG. Cover 1,537 tokens, seed 43, successful saves, hits, failed
writes, low-memory, two references, text-only and 4096².

At 1,280 tokens keep depth two on both arms as a memory control.
Use the [earlier submission limits](contract-lazy-reference-depth.md#scope-and-decision)
for both median physical peaks (sampled process tree and DiT).
At each changed length, B must stay at or below 9.75 GiB,
105% of B at 1,280 tokens and 130% of A at the same length.
This bounds the cost relative to both the shorter two-block
path and the current one-block path. Apply the gates to the
entire range. Keep depth one if any tested length fails.

Use the [pinned lettering prompts](../benchmarks/results/m5-max-36gb-lazy-long-block-v1.json),
gallery teapot and seed 777. Warm private vision and VAE caches
per arm. Measure fresh unprofiled processes from launch through
exit including tensor hashing. After matched warmups, rotate
ABBA / BAAB / ABBA at each length with 100 repetitions per
probe block and one per edit block. Compare medians of three
block medians. Retain and repeat swap growth, native overlap,
model service activity of at least 0.1 CPU seconds per request
(0.15 at 4096²), or operator, wall or DiT spread above 5% within
either arm (max/min minus one). Require lower unprofiled wall
and DiT times in every block and median savings above both
spreads at each changed length. Keep A on uncertainty.

## Reproduction

Use separate Release binaries with an identical Metal library.
The paired probe compares depths one and two against synchronous
execution with single-reference modality tags.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label lazy-long-pipeline
for rows in 3329 3456 3584; do
  .build/onyx-dit-modulation-probe "$rows" --gathered-pipeline
done
```

## Episode 1 · 2026-12-29 UTC · PROMOTED

All nine interleaved blocks improved wall and DiT times.
Wall time fell 7.61–7.76% and DiT time fell 9.31–9.56%.
At each length, these gains exceeded the spread in either arm.
Sampled process-tree peaks rose by 1.047–1.078 GiB (17.70–18.30%).
Sampling can miss brief peaks. Host prefetch wait increased by
9–39 ms and can overlap GPU work.

At each changed length both median physical peaks stayed below
9.75 GiB, 105% of B at 1,280 tokens and 130% of A at the same
length. The 1,280-token control used depth two in both builds.
At 1,536 tokens the DiT peak was 3.79% above this control.

| Tokens | Metric | A depth one | B depth two | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 30.265 | 27.916 | −7.76% | 0.18% / 0.36% |
| 1,281 | DiT (s) | 24.937 | 22.553 | −9.56% | 0.24% / 0.19% |
| 1,281 | Sampled tree peak (GiB) | 5.814 | 6.861 | +18.01% | 0.23% / 0.13% |
| 1,281 | DiT physical peak (GiB) | 5.809 | 6.831 | +17.59% | 0.11% / 0.80% |
| 1,281 | Prefetch wait (ms) | 1091.237 | 1130.130 | +3.56% | 2.59% / 3.13% |
| 1,408 | Full edit (s) | 30.930 | 28.531 | −7.76% | 0.23% / 0.14% |
| 1,408 | DiT (s) | 25.462 | 23.031 | −9.55% | 0.12% / 0.03% |
| 1,408 | Sampled tree peak (GiB) | 5.890 | 6.968 | +18.30% | 0.61% / 0.16% |
| 1,408 | DiT physical peak (GiB) | 5.891 | 6.938 | +17.76% | 0.52% / 0.38% |
| 1,408 | Prefetch wait (ms) | 1001.639 | 1011.122 | +0.95% | 3.75% / 1.55% |
| 1,536 | Full edit (s) | 31.818 | 29.397 | −7.61% | 0.26% / 0.17% |
| 1,536 | DiT (s) | 26.204 | 23.765 | −9.31% | 0.12% / 0.14% |
| 1,536 | Sampled tree peak (GiB) | 6.020 | 7.086 | +17.70% | 0.46% / 0.26% |
| 1,536 | DiT physical peak (GiB) | 5.971 | 7.066 | +18.33% | 0.16% / 1.06% |
| 1,536 | Prefetch wait (ms) | 838.732 | 859.551 | +2.48% | 0.88% / 2.39% |

| Tokens | B tree (GiB) | B DiT (GiB) | Tree vs 1,280 | DiT vs 1,280 |
| ---: | ---: | ---: | ---: | ---: |
| 1,280 | 6.861 | 6.808 | — | — |
| 1,281 | 6.861 | 6.831 | +0.01% | +0.34% |
| 1,408 | 6.968 | 6.938 | +1.56% | +1.91% |
| 1,536 | 7.086 | 7.066 | +3.28% | +3.79% |

The paired probe checked two dependent blocks with different
tables, feeding the first residual into the second block. All
eight BF16 outputs matched synchronous execution at each shape.
The probe uses the single-reference tag layout and waits for
the last batch. Times cover two blocks of gathered modulation,
excluding Q4 projections, attention and streaming.
The 5% spread rule required one repeat at 3,329 rows and
two at 3,456 rows. A spread reached 9.75% in the excluded
runs. All three lengths passed on their final attempt.

| Rows | A depth one (ms) | B depth two (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,329 | 17.053 | 15.828 | −7.18% |
| 3,456 | 19.516 | 17.447 | −10.60% |
| 3,584 | 20.294 | 18.134 | −10.64% |

All 48 timed edits matched the pinned conditioning, embeddings,
noise, latent and PNG hashes. Both builds made 1,200 FP32-scale
NAX and eight MPSGraph Q4 calls per timed edit and read
85,658,962,496 logical weight bytes. The four lettering prompts
used the gallery teapot, seed 777, warm private vision and VAE
caches, six dense PDD evaluations and FP32 decoding.

Each edit ran in a fresh unprofiled process including launch,
tensor hashing and exit. After matched warmups, the order at
each length was ABBA, BAAB, ABBA. Values are medians of the
three block medians. Spread is max/min minus one within each
arm. Results cover these requests on one device.

The 17 controls matched the pinned outputs. At 1,281 tokens,
seed 43 reproduced the same output on A and B with depths
one and two respectively. A successful save and a reopen
on each build kept depth zero with gathered modulation and
MPSGraph Q4. Reopens preserved each cache file's checksum,
inode, size and modification time. With 1,537 tokens, a
blocked write, two references, low-memory or 4096², depth
stayed zero. Text-only kept depth two. Policy tests also
cover unavailable caches.

We repeated two partial blocks at 1,280 and 1,281 tokens, two
B warmups at 1,408 and 1,536 and one A cache fill after swap growth.
The largest increase was 371,851,264 bytes during B's first
1,536-token warmup. The raw record retains all exclusions.
No accepted edit had swap growth or detected native overlap.

The two separate 1,281-token profiles measured 1115.569 and
1039.632 ms of prefetch wait in step one on A and B. These
profiles are excluded from the timing comparison.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-lazy-long-pipeline-v1.json)
