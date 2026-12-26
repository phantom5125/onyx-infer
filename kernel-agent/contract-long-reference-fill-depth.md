# Two-block submission on longer single-reference fills

2026-12-26 · [#137](https://github.com/phantom5125/onyx-infer/issues/137)
· baseline 92f2635 · M5 Max 36 GiB · H3 W4S64

The [longer NAX fill study](../benchmarks/results/m5-max-36gb-long-reference-fill-nax-v1.json)
spent 32.305 of 37.315 s in DiT at 1,186 tokens and 33.014 of
38.191 s at 1,280 with individual submissions. Compare the same
requests with individual submissions (A) and two blocks in flight
(B). Use 1,185 tokens at depth two in both builds as a memory
control. The control changes prompt length and cannot establish
the latency effect.

## Scope and decision

Only change performance-priority successful modulation saves with one
32×32 reference grid and 1,186–1,280 combined tokens. Require M5
Max 36 GiB, 1024² output, MPSGraph linears, prefetch and zero
weight cache budget. Preserve gathered BF16 modulation, FP32-scale
NAX, retained scales, dense attention, RNG, six PDD evaluations
and FP32 VAE. Reuse the existing graph queue and buffers. No new
cache keys, formats or user options.

Before timing, cap each median physical peak on B (sampled tree
and DiT lifetime) at **7.25 GiB** and **105% of the corresponding
1,185-token B median**. The previous short control sampled 6.831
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
85,658,962,496 logical weight bytes per timed fill. Check 1,229 and
1,281 tokens, changed seed, cache hits, disabled caching,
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
.venv/bin/python tools/native_validate.py --suite contract --label long-fill-depth
for rows in 3234 3277 3328; do
  .build/onyx-dit-modulation-probe "$rows" --gathered-depth
done
```

Follow the [paired fill procedure](contract-long-reference-fill-nax.md#reproduction)
with the gallery teapot and seed 777. Prime separate vision and VAE
caches per build using the 1,186-token request. Warm each arm once
per length. Start a fresh child with an empty private modulation
directory for every fill. Include launch, tensor hashing and exit
in wall time. Reopen each timed table in a separate untimed edit
and verify the checksum, inode, modification time and outputs.

## Episode 1 · 2026-12-26 · PROMOTED

### Two dependent modulation blocks

| Rows | A individual (ms) | B depth two (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,234 | 21.643 | 14.923 | −31.05% |
| 3,277 | 21.366 | 14.576 | −31.78% |
| 3,328 | 21.952 | 15.145 | −31.01% |

Each gathered variant matched 423,155,712 BF16 words across three
shapes against synchronous execution. The second block consumes the
first block's residual with a different table. B commits each batch
on the same queue before waiting on its predecessor. The probe drains
the second batch before comparing all eight outputs. Full edits
drain the last batch before slicing the target at each PDD step.
The probe excludes attention, projections and weight streaming.

### Complete edits

Both builds used depth two at 1,185 tokens. At the two longer
lengths A used individual submissions and B used depth two.

| Tokens | Metric | A | B | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,185 | Full edit (s) | 28.659 | 28.671 | +0.04% | 0.31% / 0.34% |
| 1,185 | DiT (s) | 23.508 | 23.517 | +0.04% | 0.05% / 0.12% |
| 1,185 | Sampled tree peak (GiB) | 6.836 | 6.847 | +0.16% | 0.21% / 0.23% |
| 1,185 | DiT physical peak (GiB) | 6.794 | 6.793 | −0.01% | 0.12% / 0.21% |
| 1,185 | Prefetch wait (ms) | 3210.327 | 3210.217 | −0.00% | 0.80% / 0.36% |
| 1,186 | Full edit (s) | 37.655 | 28.763 | −23.62% | 0.31% / 0.21% |
| 1,186 | DiT (s) | 32.419 | 23.527 | −27.43% | 0.21% / 0.13% |
| 1,186 | Sampled tree peak (GiB) | 5.235 | 6.845 | +30.75% | 1.87% / 0.16% |
| 1,186 | DiT physical peak (GiB) | 5.284 | 6.786 | +28.42% | 1.58% / 0.23% |
| 1,186 | Prefetch wait (ms) | 3151.008 | 3210.292 | +1.88% | 1.09% / 0.92% |
| 1,280 | Full edit (s) | 38.453 | 29.278 | −23.86% | 0.54% / 0.10% |
| 1,280 | DiT (s) | 33.139 | 23.976 | −27.65% | 0.35% / 0.30% |
| 1,280 | Sampled tree peak (GiB) | 5.356 | 6.917 | +29.14% | 1.16% / 0.07% |
| 1,280 | DiT physical peak (GiB) | 5.349 | 6.865 | +28.35% | 2.38% / 0.02% |
| 1,280 | Prefetch wait (ms) | 3170.022 | 3212.568 | +1.34% | 0.69% / 1.55% |

All six long-prompt blocks reduced both wall and DiT times.
Both gains exceeded the larger spread at each endpoint. Each timed
fill used gathered modulation, 1,200 FP32-scale NAX calls, eight
MPSGraph Q4 calls and 85,658,962,496 logical weight bytes.

Median sampled tree peaks rose by 1.610 and 1.561 GiB over
individual submissions. Against B at 1,185 tokens (6.847 GiB sampled
tree, 6.793 GiB DiT), tree peaks changed by −0.03% and +1.02% and
DiT peaks by −0.11% and +1.06%. All four medians met the 7.25 GiB
and +5% limits. Sampling can miss short peaks. Median prefetch wait
including drain rose from 3.151 to 3.210 s and 3.170 to 3.213 s,
already included in DiT time.

All 36 timed edits matched the [pinned hashes](../benchmarks/results/m5-max-36gb-long-reference-fill-nax-v1.json).
Both builds preserved the original table checksum, inode and
modification time across hits.

We repeated five blocks after system swap grew. At 1,186 tokens this
affected block one twice (B +327,680 and +7,405,568 bytes) and block
three (B +1,310,720). At 1,280 it affected block two twice (A +327,680
and +720,896). We also repeated the 4096² fill control (+655,360
bytes) and five reopens (four 1024² at +327,680 bytes each and one
4096² at +2,424,832 bytes). No accepted edit had swap growth or
detected native overlap.

At 1,229 tokens and on seed 43, A used depth zero and B used two.
Two references retained indexed modulation at depth zero. Disabled
caching, a blocked save, 1,281 tokens, low-memory at 1,186 tokens
and 4096² used MPSGraph Q4 and gathered modulation at depth zero.
All controls matched the pinned hashes. Separate children reopened
all 67 saved tables, including all 36 accepted timed fills. Every
reopen preserved the file checksum, inode, modification time and
pinned outputs. The 36 timed tables reopened at depth two with
indexed modulation on both builds.

[Raw samples, controls and exclusions](../benchmarks/results/m5-max-36gb-long-reference-fill-depth-v1.json)
