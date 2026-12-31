# Two blocks in flight on long single-reference cache fills

2026-12-30 UTC · [#176](https://github.com/phantom5125/onyx-infer/issues/176)
· 1e6c6de · Apple M5 Max 36 GiB · H3 W4S64

The [previous NAX fills](../benchmarks/results/m5-max-36gb-long-fill-q4-v1.json)
took 38.487, 39.494 and 40.894 s at 1,281, 1,408 and 1,536 combined
text and vision tokens. DiT took 33.333, 34.140 and 35.377 s.
Compare individual submissions (A) with two blocks in flight (B).
Remeasure the 1,280-token control at depth two on both builds.

## Scope and decision

Only change performance-priority successful modulation saves with
one 32×32 reference grid, 1,281–1,536 combined tokens, 1024² output,
M5 Max 36 GiB, MPSGraph linears, prefetch and zero weight cache
budget. Reuse the existing queue and drain before the final layer
of each step. Preserve gathered BF16 modulation, retained scales,
1,200 FP32-scale NAX and eight MPSGraph Q4 calls, 85,658,962,496
logical weight bytes, six dense PDD evaluations, RNG and FP32 VAE.
Keep cache hits, disabled caching, failures, buffers, kernel code,
weight packing and cache formats unchanged.

Use the [earlier save limits](contract-long-reference-fill-depth.md#scope-and-decision).
Cap each median physical peak on B (sampled process tree and DiT)
at 7.25 GiB and 105% of the corresponding 1,280-token B median.
Report costs relative to A separately. Require wall and DiT times
to fall in all three blocks and median gains to exceed both
within-arm spreads at every changed length. Keep individual
submissions on uncertainty.

Require Release CTest and pytest on both builds before timing.
Compare all eight BF16 outputs from two dependent gathered blocks
against synchronous execution with distinct tables and a final
drain. Require bitwise equality. Report probe latency separately.
Verify conditioning, embeddings, noise, latent, PNG and table
payload hashes against #174. Reopen all 48 timed fills separately.
Require indexed depth-two hits with unchanged file checksum,
inode, size, modification time and exact outputs. Check seed 43,
1,537 tokens, disabled caching, failed writes, text-only, two
references, low-memory and 4096².

Use matched warmups and ABBA / BAAB / ABBA with 100 repetitions
per probe sample and one per edit. Compare medians of three block
medians. Retain and repeat swap growth, native overlap, model server
activity of at least 0.1 CPU seconds per request (0.15 at 4096²),
or spread above 5% within either arm in probe latency, edit wall
time or DiT time (max/min minus one).

## Reproduction

Use separate Release binaries and the same compiled Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-fill-depth
for rows in 3329 3456 3584; do
  .build/onyx-dit-modulation-probe "$rows" --gathered-depth
done
```

Follow the [fill procedure](contract-long-fill-q4.md#reproduction)
with the [pinned prompts](../benchmarks/results/m5-max-36gb-long-fill-q4-v1.json),
gallery teapot and seed 777. Prime separate vision and VAE caches
per build using the 1,281-token request. For every fill start
a fresh unprofiled child with an empty private modulation directory.
Include launch, tensor hashing, the save and exit in wall time.
Verify the saved file and reopen it outside the timing interval.

## Episode 1 · 2026-12-31 UTC · PROMOTED

Across the three changed lengths, wall time fell 9.25–9.58 s
(23.46–23.89%) and DiT time fell 27.26–27.66%. Both improved in
all nine interleaved blocks. Each median gain exceeded the timing
spread of both builds. Host prefetch wait increased 43–53 ms.

The sampled process-tree peak rose 1.63–1.72 GiB (30.78–31.78%).
The highest B medians were 7.144 GiB for the tree and 7.118 GiB
for DiT. Both were below 7.25 GiB and 105% of the corresponding
1,280-token B median (6.928 GiB for the tree and 6.895 GiB for
DiT). These limits apply to medians. One of the six timed B
saves at 1,536 tokens reached 7.255 GiB in the sampled tree.
That sample is included. Sampling can miss brief peaks. The
low-memory policy is unchanged.

All 48 timed saves matched the pinned conditioning, embedding,
noise, latent, PNG and table payload hashes. Each read
85,658,962,496 logical weight bytes and issued 1,200 FP32-scale
NAX and eight MPSGraph Q4 calls. These results cover the tested
prompts on one device.

| Tokens | Metric | A | B depth two | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,280 | Full edit (s) | 29.075 | 29.035 | −0.14% | 0.24% / 0.14% |
| 1,280 | DiT (s) | 23.951 | 23.930 | −0.09% | 0.15% / 0.09% |
| 1,280 | Sampled tree peak (GiB) | 6.929 | 6.928 | −0.01% | 0.76% / 0.28% |
| 1,280 | DiT physical peak (GiB) | 6.878 | 6.895 | +0.25% | 0.80% / 0.50% |
| 1,280 | Prefetch wait (ms) | 3222.663 | 3180.487 | −1.31% | 2.02% / 0.78% |
| 1,281 | Full edit (s) | 38.722 | 29.470 | −23.89% | 0.07% / 0.35% |
| 1,281 | DiT (s) | 33.490 | 24.227 | −27.66% | 0.04% / 0.21% |
| 1,281 | Sampled tree peak (GiB) | 5.296 | 6.926 | +30.78% | 0.32% / 0.06% |
| 1,281 | DiT physical peak (GiB) | 5.270 | 6.900 | +30.92% | 0.71% / 0.71% |
| 1,281 | Prefetch wait (ms) | 3159.883 | 3202.468 | +1.35% | 1.06% / 1.20% |
| 1,408 | Full edit (s) | 39.734 | 30.269 | −23.82% | 0.36% / 0.17% |
| 1,408 | DiT (s) | 34.321 | 24.840 | −27.62% | 0.27% / 0.19% |
| 1,408 | Sampled tree peak (GiB) | 5.358 | 7.027 | +31.14% | 0.25% / 0.07% |
| 1,408 | DiT physical peak (GiB) | 5.356 | 6.972 | +30.17% | 1.22% / 0.23% |
| 1,408 | Prefetch wait (ms) | 3132.678 | 3185.991 | +1.70% | 0.48% / 1.29% |
| 1,536 | Full edit (s) | 40.846 | 31.264 | −23.46% | 0.41% / 0.11% |
| 1,536 | DiT (s) | 35.293 | 25.672 | −27.26% | 0.25% / 0.18% |
| 1,536 | Sampled tree peak (GiB) | 5.422 | 7.144 | +31.78% | 1.25% / 0.83% |
| 1,536 | DiT physical peak (GiB) | 5.423 | 7.118 | +31.26% | 3.32% / 0.79% |
| 1,536 | Prefetch wait (ms) | 3139.922 | 3184.013 | +1.40% | 0.23% / 1.35% |

We measured fresh unprofiled edits with the gallery teapot, lettering
prompts, seed 777, six dense PDD evaluations and FP32 VAE. Vision
and VAE caches were warm and private to each build. Each edit
started a new process with an empty modulation directory. Wall
time includes launch, tensor hashing, the save and exit. File
verification, reopens and weight profiles ran separately.

At 1,280 tokens both builds used depth two as a memory control.
At 1,281, 1,408 and 1,536 tokens A used individual submissions and
B kept two blocks in flight. After matched warmups at each length
the order was ABBA, BAAB, ABBA. We compare medians of three block
medians. Spread is max/min minus one within each arm.

For each shape, the two dependent blocks used distinct tables.
The second block consumed the first block's residual. The probe
waited for the second submission before comparing all eight BF16
outputs with synchronous execution. Both arms matched bitwise.
We rotated ABBA, BAAB, ABBA with 100 repetitions per block.
The probe excludes projections, attention and weight streaming.

| Rows | A individual (ms) | B depth two (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,329 | 18.156 | 15.113 | −16.76% |
| 3,456 | 18.964 | 15.731 | −17.05% |
| 3,584 | 24.730 | 17.751 | −28.22% |

All 48 entries reopened in separate processes. Each was an
indexed NAX hit at depth two and read 59,516,883,008 logical
weight bytes. Every reopen matched its original latent and PNG
and preserved the file checksum, inode, size and modification time.

All 17 additional controls matched pinned outputs. At 1,281
tokens with seed 43, A used individual submissions and B used
depth two. Both used individual gathered MPSGraph Q4 submissions
at 1,537 tokens and on blocked writes at 1,281. Disabled caching
at 1,281 kept gathered NAX at depth two. Text-only also kept
NAX at depth two. B used indexed NAX at depth zero on the
two-reference save and gathered MPSGraph Q4 at depth zero on
low-memory and 4096² saves. Policy tests cover unavailable caches.

We repeated six blocks for swap growth, one each at 1,280 and
1,281 tokens and two each at 1,408 and 1,536. Swap growth also
required repeating a B warmup at 1,408. We also repeated two reopens,
the B low-memory control and the A weight profile due to swap
growth. The largest increase was 439,353,344 bytes in that profile.
The raw data retains excluded attempts. No accepted sample
had swap growth or detected native overlap.

Separate 1,281-token profiles recorded 3169.041 and 3149.136 ms
of host prefetch wait before the first sampling step on A and B.
During the six sampling steps the wait totaled 0.535 ms on A
and 53.438 ms on B. Both profiles are excluded from the timing
comparison.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-fill-depth-v1.json)
