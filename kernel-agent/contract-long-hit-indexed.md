# Indexed modulation on single-reference hits at 1,281–1,536 tokens

2026-12-30 UTC · [#170](https://github.com/phantom5125/onyx-infer/issues/170)
· f9a22d7 · Apple M5 Max 36 GiB · H3 W4S64

The [NAX hit comparison](../benchmarks/results/m5-max-36gb-long-hit-q4-v1.json)
spent 28.998, 29.834 and 30.947 s in DiT out of 34.064, 35.105
and 36.393 s at 1,281, 1,408 and 1,536 combined text and vision
tokens. Each block gathered modulation rows into six tensors.
Test the [indexed path used on shorter hits](contract-long-reference-hit-indexed.md)
without changing projection dispatch or submission depth.

## Scope and decision

Compare gathering BF16 rows (A) with indexing the compact table
in both RMS norms and both gated residuals (B). Restrict B to
modulation cache hits with performance priority, M5 Max 36 GiB,
1024² output, one 32×32 reference grid, 1,281–1,536 combined
tokens, MPSGraph linears, prefetch and a zero weight cache budget.
Keep individual submissions, retained scales, 1,200 FP32-scale
NAX and eight MPSGraph Q4 calls, 59,516,883,008 logical weight
bytes, six dense PDD evaluations, RNG and FP32 VAE. Preserve
kernel code, file formats, buffers outside modulation, saves,
disabled caching and fallback paths. No new buffers or flags.

Require Release CTest and pytest on both builds. Test the two
norms and two residuals with single-reference modality tags at
3,329, 3,456 and 3,584 rows. Require bitwise equality for every
BF16 output and lower isolated median time at all three shapes.
For each hit require the pinned table payload, unchanged full
file checksum, inode, size and modification time. Require exact
conditioning, embedding, noise, latent and PNG hashes. Check
seed 43, 1,280 and 1,537 tokens, saves, disabled caching, blocked
writes, two references, low-memory, text-only and 4096².

After matched warmups, rotate ABBA / BAAB / ABBA with 100
repetitions per probe block and one per edit block. Measure
fresh unprofiled processes including launch, tensor hashing and
exit. Retain and repeat swap growth, native overlap, model
service activity of at least 0.1 CPU seconds per request (0.15
at 4096²) or operator, wall or DiT spread above 5% within either
arm (max/min minus one). Compare medians of block medians at
1,281, 1,408 and 1,536 tokens. Require lower wall and DiT times
in all blocks with median gains above both spreads. Allow at
most 1% growth in each median physical peak (sampled tree and
DiT) at every length. Keep gathered modulation on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-hit-indexed
for rows in 3329 3456 3584; do
  .build/onyx-dit-modulation-probe "$rows"
done
```

Follow the [matched hit procedure](contract-long-hit-q4.md#reproduction)
with the [pinned lettering prompts](../benchmarks/results/m5-max-36gb-long-hit-q4-v1.json),
gallery teapot and seed 777. Prime separate vision, VAE and
modulation caches with a successful save at 1,281 tokens on each
arm. Preserve each table across prompts. Check full file integrity
outside the timed interval. The key includes the native binary,
so compare the payload across builds.

## Episode 1 · 2026-12-30 UTC · PROMOTED

Wall time fell by 1.52–1.56 s (4.25–4.42%) and DiT time by
4.88–5.15%. All nine interleaved blocks improved both times.
At every length the median gains exceeded the timing spread of
both builds. Sampled process-tree peaks fell by 216–229 MiB
(4.01–4.25%). Sampling can miss brief peaks. Median host prefetch
wait rose by 0.038–0.067 ms and stayed below 0.62 ms.

All 36 timed edits matched the pinned conditioning, embedding,
noise, latent and PNG hashes. Each hit kept the cache file's
checksum, inode, size and modification time. Both builds used
1,200 FP32-scale NAX and eight MPSGraph Q4 calls per edit and
read 59,516,883,008 logical weight bytes.

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 34.441 | 32.918 | −4.42% | 0.44% / 0.55% |
| 1,281 | DiT (s) | 29.295 | 27.785 | −5.15% | 0.60% / 0.55% |
| 1,281 | Sampled tree peak (GiB) | 5.228 | 5.006 | −4.25% | 1.63% / 0.18% |
| 1,281 | DiT physical peak (GiB) | 5.300 | 5.039 | −4.91% | 0.92% / 1.77% |
| 1,281 | Prefetch wait (ms) | 0.513 | 0.566 | +10.39% | 12.76% / 20.51% |
| 1,408 | Full edit (s) | 35.552 | 33.989 | −4.40% | 0.29% / 0.17% |
| 1,408 | DiT (s) | 30.143 | 28.645 | −4.97% | 0.25% / 0.12% |
| 1,408 | Sampled tree peak (GiB) | 5.266 | 5.054 | −4.01% | 0.95% / 0.86% |
| 1,408 | DiT physical peak (GiB) | 5.289 | 5.111 | −3.36% | 1.07% / 1.56% |
| 1,408 | Prefetch wait (ms) | 0.578 | 0.616 | +6.64% | 4.40% / 10.96% |
| 1,536 | Full edit (s) | 36.708 | 35.149 | −4.25% | 0.22% / 0.25% |
| 1,536 | DiT (s) | 31.171 | 29.649 | −4.88% | 0.08% / 0.18% |
| 1,536 | Sampled tree peak (GiB) | 5.325 | 5.102 | −4.20% | 0.64% / 0.18% |
| 1,536 | DiT physical peak (GiB) | 5.353 | 5.130 | −4.17% | 1.72% / 1.47% |
| 1,536 | Prefetch wait (ms) | 0.513 | 0.580 | +13.05% | 16.74% / 12.53% |

All BF16 outputs from the two norms and two gated residuals
matched bitwise. Median blocking probe time fell 35.83–41.49%.
The probe excludes attention, projections and weight streaming.
The final column counts six expanded BF16 tensors
per block (6 × rows × 5,376 × 2 bytes). Process peaks are
measured separately.

The first three attempts at 3,329 rows exceeded the 5% timing
spread limit. The highest spread was 46.56%. All three shapes
passed on the retained attempts. Compare A and B within each
shape. The absolute times varied between runs.

| Rows | A gathered (ms) | B indexed (ms) | Change | Gather output avoided (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 3,329 | 12.714 | 8.146 | −35.92% | 204.81 |
| 3,456 | 13.024 | 8.357 | −35.83% | 212.62 |
| 3,584 | 10.527 | 6.160 | −41.49% | 220.50 |

All 21 controls matched the pinned outputs. Seed 43 gave
identical results at 1,281 tokens. Hits at 1,280 kept indexed
NAX at depth two. Both builds used gathered MPSGraph Q4 at
depth zero for 1,537-token hits, successful saves at 1,281 and
1,536, and blocked writes at 1,281. With caching disabled at
1,281 both used gathered NAX at depth two. Text-only also kept
NAX at depth two. The candidate kept indexed NAX at depth zero
on the two-reference hit and gathered MPSGraph Q4 at depth
zero on low-memory and 4096² hits. Policy tests cover unavailable
caches.

Swap growth required repeating six timing blocks (two at
1,281, one at 1,408 and three at 1,536) and three controls
(A saves at 1,281 and 1,536 and the B 4096² edit). The raw
record retains the excluded samples. No accepted request had
swap growth or detected native overlap.

Two separate 1,281-token profiles recorded 0.282 and 0.278 ms
of first-step host prefetch wait on A and B. Both were excluded
from the timing comparison.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-hit-indexed-v1.json)
