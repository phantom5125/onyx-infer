# One blocking submission per block on long lazy NAX edits

2026-12-29 UTC · [#164](https://github.com/phantom5125/onyx-infer/issues/164)
· c4c45c2 · Apple M5 Max 36 GiB · H3 W4S64

With [individual submissions](../benchmarks/results/m5-max-36gb-lazy-individual-nax-v1.json),
DiT took 30.388, 31.294 and 32.489 s at 1,281, 1,408 and
1,536 combined tokens. Wall medians were 35.695, 36.767 and
38.093 s. The 1,280-token control used two blocks in flight
and spent 22.280 s in DiT on a different prompt. Test one
blocking submission per block at fixed shapes and Q4 dispatch.

## Scope and gates

Compare individual submissions (A) and one batch per DiT block
with a wait at the end of each block (B). Limit B to performance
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
path and the current individual submissions.

Use the [pinned lettering prompts](../benchmarks/results/m5-max-36gb-lazy-individual-nax-v1.json),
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
Run the paired probes from B to use the extended reference tags.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label lazy-long-block
for rows in 3329 3456 3584; do
  .build/onyx-dit-modulation-probe "$rows" --gathered-block
done
```

## Episode 1 · 2026-12-29 UTC · PROMOTED

Wall time fell 15.88–16.55% and DiT time fell 18.69–19.55%.
Every interleaved block improved both times. At each length,
median savings exceeded the spread in either arm. Sampled
process-tree peaks rose by 0.295–0.344 GiB (5.29–6.23%).
Tree sampling can miss brief peaks. Prefetch wait rose from
2–21 ms to 854–1,105 ms. This host wait can overlap GPU work
and is included in DiT time.

Both median physical peaks stayed below 9.75 GiB, 105% of B
at 1,280 tokens and 130% of A at the same length. The 1,280-token
control used two blocks in flight in both builds.

| Tokens | Metric | A individual | B one block | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 36.022 | 30.300 | −15.88% | 0.09% / 0.19% |
| 1,281 | DiT (s) | 30.676 | 24.944 | −18.69% | 0.22% / 0.18% |
| 1,281 | Sampled tree peak (GiB) | 5.511 | 5.855 | +6.23% | 0.40% / 0.81% |
| 1,281 | DiT physical peak (GiB) | 5.539 | 5.812 | +4.92% | 0.41% / 0.13% |
| 1,281 | Prefetch wait (ms) | 21.017 | 1104.867 | +5156.99% | 19.28% / 4.17% |
| 1,408 | Full edit (s) | 37.006 | 30.966 | −16.32% | 0.03% / 0.08% |
| 1,408 | DiT (s) | 31.457 | 25.444 | −19.11% | 0.09% / 0.08% |
| 1,408 | Sampled tree peak (GiB) | 5.570 | 5.865 | +5.29% | 1.05% / 0.94% |
| 1,408 | DiT physical peak (GiB) | 5.622 | 5.877 | +4.55% | 0.33% / 0.18% |
| 1,408 | Prefetch wait (ms) | 8.454 | 996.430 | +11685.88% | 345.42% / 2.82% |
| 1,536 | Full edit (s) | 38.244 | 31.916 | −16.55% | 0.14% / 0.22% |
| 1,536 | DiT (s) | 32.614 | 26.238 | −19.55% | 0.12% / 0.24% |
| 1,536 | Sampled tree peak (GiB) | 5.680 | 6.003 | +5.69% | 0.91% / 0.54% |
| 1,536 | DiT physical peak (GiB) | 5.703 | 5.977 | +4.81% | 1.01% / 0.31% |
| 1,536 | Prefetch wait (ms) | 2.051 | 853.773 | +41517.21% | 3.13% / 3.05% |

| Tokens | B tree (GiB) | B DiT (GiB) | Tree vs 1,280 | DiT vs 1,280 |
| ---: | ---: | ---: | ---: | ---: |
| 1,280 | 6.856 | 6.802 | — | — |
| 1,281 | 5.855 | 5.812 | −14.61% | −14.56% |
| 1,408 | 5.865 | 5.877 | −14.46% | −13.60% |
| 1,536 | 6.003 | 5.977 | −12.44% | −12.13% |

The paired probe checked two dependent blocks with different
tables, feeding the first residual into the second block. All
eight BF16 outputs matched synchronous execution at each shape.
The probe uses the single-reference tag layout and waits for
the last batch. Times cover two blocks of gathered modulation,
excluding Q4 projections, attention and streaming.

| Rows | A individual (ms) | B one block (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,329 | 23.058 | 18.197 | −21.08% |
| 3,456 | 23.633 | 18.752 | −20.65% |
| 3,584 | 18.935 | 17.005 | −10.19% |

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
zero and one respectively. A successful save and a reopen
on each build kept depth zero with gathered modulation and
MPSGraph Q4. Reopens preserved each cache file's checksum,
inode, size and modification time. With 1,537 tokens, a
blocked write, two references, low-memory or 4096², depth
stayed zero. Text-only kept depth two. Policy tests also
cover unavailable caches.

Swap growth required repeating warmups at 1,281 and 1,536 tokens
and one partial block at each of the three changed lengths. The largest increase
was 360,644,608 bytes during B's first 1,536-token warmup.
One two-reference control also ran twice. The raw record retains all exclusions. No accepted
edit had swap growth or detected native overlap.

The two separate 1,281-token profiles measured 107.062 and
1103.234 ms of prefetch wait in step one on A and B. These
profiles are excluded from the timing comparison.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-lazy-long-block-v1.json)
