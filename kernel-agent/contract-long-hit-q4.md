# FP32-scale NAX on single-reference cache hits at 1,281–1,536 tokens

2026-12-29 UTC · [#168](https://github.com/phantom5125/onyx-infer/issues/168)
· 24cdae2 · Apple M5 Max 36 GiB · H3 W4S64

Two [cache hit controls](../benchmarks/results/m5-max-36gb-lazy-long-pipeline-v1.json)
at 1,281 tokens took 35.774 and 36.169 s including 30.722 and
31.023 s in DiT. Both used 1,208 MPSGraph Q4 dispatches. The
disabled-cache path used NAX with two blocks in flight, different
table production and more logical reads. Isolate the cost of
projections on matched hits with individual submissions.

## Scope and decision

Compare 1,208 MPSGraph Q4 dispatches (A) against 1,200 existing
FP32-scale NAX and eight MPSGraph Q4 dispatches (B). Restrict B
to hits with performance priority, M5 Max 36 GiB, 1024² output,
one 32×32 grid, 1,281–1,536 combined text and vision tokens,
MPSGraph linears, prefetch and a zero weight cache budget.
Keep depth zero, gathered BF16 modulation, retained scales,
59,516,883,008 logical weight bytes, six dense PDD evaluations,
RNG and FP32 VAE. Keep kernels, buffers, pack and cache formats,
saves, disabled caching and other dispatch paths unchanged.

Require Release CTest and pytest on both builds. Repeat the
[paired projection probes](contract-lazy-individual-nax.md)
for block-zero QKV, attention output, FC1 and FC2 at 3,329,
3,456 and 3,584 rows. Require real NAX dispatch, identical BF16
words, lower medians at all 12 shapes and finite absolute error
at most `0.05 + 0.005 * abs(expected)` on 96 FP64 dot products
per shape with offset-8 W4S64 and BF16 weights reconstructed
from FP32 scales.

Use the pinned lettering prompts, gallery teapot, seed 777 and
separate private modulation, vision and VAE caches per arm. Pin
the modulation table payload and require each hit to preserve
the file checksum, inode, size and modification time. Require
exact conditioning, embedding, noise, latent and PNG hashes.
Check seed 43, 1,280 and 1,537 tokens, saves, disabled caching,
blocked writes, two references, low-memory, text-only and 4096².

After matched warmups, rotate ABBA / BAAB / ABBA with 12
repetitions per probe block and one per edit block. Measure fresh
unprofiled processes including launch, tensor hashes and exit.
Retain and repeat swap growth, native overlap, model service
activity of at least 0.1 CPU seconds per request (0.15 at 4096²)
or operator, wall or DiT spread above 5% within either arm
(max/min minus one). Compare medians of block medians at 1,281,
1,408 and 1,536 tokens. Require lower wall and DiT times in all
blocks with median gains above both spreads. Allow at most 1%
growth in both median physical peaks (sampled tree and DiT)
at each length. Keep A on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-hit-q4
for rows in 3329 3456 3584; do
  for op in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$op" "$rows" --paired-exact
  done
done
```

Follow the [hit procedure](contract-long-reference-hit-nax.md#reproduction)
using the `prompts` from the [pinned edits](../benchmarks/results/m5-max-36gb-lazy-long-pipeline-v1.json).
Start with a successful 1,281-token save per build. Keep the
same file across all three lengths. Check its full checksum and
file metadata outside each timed interval. The cache key includes
the native binary, so compare the table payload across builds.
Use the [release measurement loop](../benchmarks/run_release_benchmarks.py)
with `--measure-dit`, `--priority performance`, the same private
`--modulation-cache` and `--reference-vae-cache` per arm, and
`--reference site/assets/gallery/teapot-1024.jpg`. Hash the
conditioning, embedding and noise tensor payloads before temporary
directory cleanup. Disable weight profiling during timing.

## Episode 1 · 2026-12-29 to 2026-12-30 UTC · PROMOTED

All nine interleaved blocks improved wall and DiT time. At each
length the median gains exceeded the timing spread of both builds.
Full edits took 1.57–1.69 s less (4.27–4.72%) and DiT time fell
4.95–5.40%. Sampled process-tree peaks fell by 2.11–2.17 GiB
(28.47–29.33%). Sampling can miss brief peaks. Median host
prefetch wait increased by 0.008–0.054 ms and stayed below
0.56 ms in both builds.

A issued 1,208 MPSGraph Q4 calls. B issued 1,200 FP32-scale NAX
and eight MPSGraph Q4 calls. Each timed hit read 59,516,883,008
logical weight bytes. All 36 edits matched the pinned conditioning,
embedding, noise, latent and PNG hashes. Each cache file kept its
checksum, inode, size and modification time.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 35.751 | 34.064 | −4.72% | 0.53% / 0.62% |
| 1,281 | DiT (s) | 30.653 | 28.998 | −5.40% | 0.48% / 0.61% |
| 1,281 | Sampled tree peak (GiB) | 7.366 | 5.206 | −29.33% | 0.14% / 0.85% |
| 1,281 | DiT physical peak (GiB) | 7.361 | 5.237 | −28.85% | 0.73% / 1.18% |
| 1,281 | Prefetch wait (ms) | 0.523 | 0.531 | +1.50% | 13.44% / 19.25% |
| 1,408 | Full edit (s) | 36.671 | 35.105 | −4.27% | 0.11% / 0.17% |
| 1,408 | DiT (s) | 31.387 | 29.834 | −4.95% | 0.11% / 0.17% |
| 1,408 | Sampled tree peak (GiB) | 7.423 | 5.309 | −28.47% | 0.05% / 1.61% |
| 1,408 | DiT physical peak (GiB) | 7.426 | 5.289 | −28.78% | 0.47% / 1.44% |
| 1,408 | Prefetch wait (ms) | 0.496 | 0.550 | +10.89% | 5.61% / 6.58% |
| 1,536 | Full edit (s) | 38.017 | 36.393 | −4.27% | 0.13% / 0.33% |
| 1,536 | DiT (s) | 32.585 | 30.947 | −5.03% | 0.08% / 0.35% |
| 1,536 | Sampled tree peak (GiB) | 7.514 | 5.344 | −28.88% | 1.28% / 0.90% |
| 1,536 | DiT physical peak (GiB) | 7.510 | 5.389 | −28.24% | 1.45% / 2.19% |
| 1,536 | Prefetch wait (ms) | 0.499 | 0.539 | +8.14% | 10.29% / 3.97% |

All 12 real-weight projection comparisons matched bitwise
and passed 1,152 sampled FP64 checks. Median operator time
fell 4.21–17.39%. The probes used resident weights. Full edits
streamed weights with prefetch.

| Rows | Projection | A MPSGraph (ms) | B NAX (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,329 | attn.qkv_proj | 19.694 | 18.696 | −5.07% |
| 3,329 | attn.out_proj | 6.392 | 6.123 | −4.21% |
| 3,329 | mlp.fc1 | 26.023 | 24.656 | −5.25% |
| 3,329 | mlp.fc2 | 13.869 | 11.457 | −17.39% |
| 3,456 | attn.qkv_proj | 20.200 | 19.128 | −5.31% |
| 3,456 | attn.out_proj | 6.567 | 6.277 | −4.42% |
| 3,456 | mlp.fc1 | 26.746 | 25.300 | −5.41% |
| 3,456 | mlp.fc2 | 13.896 | 11.702 | −15.79% |
| 3,584 | attn.qkv_proj | 21.029 | 19.860 | −5.56% |
| 3,584 | attn.out_proj | 6.812 | 6.469 | −5.04% |
| 3,584 | mlp.fc1 | 27.642 | 26.132 | −5.46% |
| 3,584 | mlp.fc2 | 14.363 | 12.088 | −15.83% |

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

Swap growth required repeating five timing blocks (two at
1,281, one at 1,408 and two at 1,536) and the first B cache
fill. The raw record retains the excluded samples. No accepted
request had swap growth or detected native overlap.

Two separate 1,281-token profiles recorded 0.258 and 0.250 ms
of first-step host prefetch wait on A and B. Both were excluded
from the timing comparison.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-hit-q4-v1.json)
