# FP32-scale NAX on single-reference cache fills at 1,281–1,536 tokens

2026-12-30 UTC · [#174](https://github.com/phantom5125/onyx-infer/issues/174)
· b2883eb · Apple M5 Max 36 GiB · H3 W4S64

In the [previous cache controls](../benchmarks/results/m5-max-36gb-long-hit-depth-v1.json)
a successful save at 1,536 tokens took 42.199 s including
36.728 s in DiT with warm vision and VAE caches. At 1,281 tokens
another save took 42.227 s with cold vision and VAE caches.
Both used 1,208 MPSGraph Q4 calls. Compare Q4 dispatch on fresh
saves with identical conditioning and warm vision and VAE caches.

## Scope and decision

Compare 1,208 MPSGraph Q4 calls (A) with 1,200 existing FP32-scale
NAX calls and eight MPSGraph Q4 calls (B). Restrict B to successful
modulation saves with performance priority, M5 Max 36 GiB,
1024² output, one 32×32 reference grid, 1,281–1,536 combined
text and vision tokens, MPSGraph linears, prefetch and zero
weight cache budget. Keep gathered BF16 modulation, individual
submissions, retained scales, 85,658,962,496 logical weight
bytes, six dense PDD evaluations, RNG and FP32 VAE. Preserve
hits, disabled caching, failures, kernel code, buffers, weight
packing and cache formats.

Require Release CTest and pytest on both builds. Test block-zero
QKV, attention output, FC1 and FC2 at 3,329, 3,456 and 3,584 rows.
Require NAX dispatch, bitwise identical BF16 words and lower
medians at every shape. Check 96 FP64 dot products per shape with
offset-8 W4S64 and BF16 weights reconstructed from FP32 scales.
Require finite absolute error at most `0.05 + 0.005 * abs(expected)`.

Use a fresh empty private modulation directory for each fill.
Require a successful save, the pinned table payload and exact
conditioning, embeddings, noise, latent and PNG hashes. Reopen
all 36 accepted timed entries separately and verify file checksums,
inode, size, modification time and indexed NAX hits at depth two.
Exclude reopens from fill timings. Check 1,280 and 1,537 tokens,
seed 43, disabled caching, failed writes, two references, low-memory,
text-only and 4096².

After matched warmups, rotate ABBA / BAAB / ABBA with 12
repetitions per probe block and one per edit block. Measure
fresh unprofiled processes including launch, tensor hashing
and exit. Retain and repeat swap growth, native overlap, model
service activity of at least 0.1 CPU seconds per request (0.15
at 4096²) or operator, wall or DiT spread above 5% within either
arm (max/min minus one). Compare medians of three block medians.
Require lower wall and DiT times in every block and median gains
above both spreads at each length. Allow at most 1% growth in
each median physical peak (sampled tree and DiT). Keep MPSGraph
Q4 on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-fill-q4
for rows in 3329 3456 3584; do
  for op in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$op" "$rows" --paired-exact
  done
done
```

Follow the [fill procedure](contract-long-reference-fill-nax.md#reproduction)
with the [pinned prompts](../benchmarks/results/m5-max-36gb-long-hit-depth-v1.json),
gallery teapot and seed 777. Prime separate vision and VAE caches
per arm with the 1,281-token request. Require a DiT `miss` and
one valid table per fill. Compare payloads across builds since
the file key includes the native binary. Check file integrity
outside the timed interval.

## Episode 1 · 2026-12-30 UTC · PROMOTED

All nine interleaved blocks improved wall and DiT times. At each
length the median gains exceeded the timing spread of both builds.
Full edits took 1.35–1.48 s less (3.20–3.70%) and DiT time fell
3.76–4.20%. Sampled process-tree peaks fell by 2.13–2.18 GiB
(28.51–28.82%). Sampling can miss brief peaks. Host prefetch
wait remained around 3.15 s. It rose by 14 and 19 ms at the
first two lengths and fell by 3 ms at 1,536 tokens.

A issued 1,208 MPSGraph Q4 calls. B issued 1,200 FP32-scale NAX
and eight MPSGraph Q4 calls. Each timed fill read 85,658,962,496
logical weight bytes. All 36 matched the pinned conditioning,
embedding, noise, latent, PNG and modulation table payload hashes.
All 36 files reopened as indexed hits at depth two. Each reopen
preserved the checksum, inode, size and modification time and
reproduced the original latent and PNG.

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 39.965 | 38.487 | −3.70% | 0.37% / 0.93% |
| 1,281 | DiT (s) | 34.795 | 33.333 | −4.20% | 0.26% / 0.66% |
| 1,281 | Sampled tree peak (GiB) | 7.469 | 5.340 | −28.51% | 0.52% / 0.90% |
| 1,281 | DiT physical peak (GiB) | 7.440 | 5.349 | −28.10% | 0.36% / 1.07% |
| 1,281 | Prefetch wait (ms) | 3147.754 | 3161.258 | +0.43% | 1.42% / 0.78% |
| 1,408 | Full edit (s) | 40.944 | 39.494 | −3.54% | 0.08% / 0.10% |
| 1,408 | DiT (s) | 35.573 | 34.140 | −4.03% | 0.07% / 0.28% |
| 1,408 | Sampled tree peak (GiB) | 7.545 | 5.370 | −28.82% | 0.85% / 0.68% |
| 1,408 | DiT physical peak (GiB) | 7.532 | 5.376 | −28.62% | 0.37% / 1.35% |
| 1,408 | Prefetch wait (ms) | 3138.711 | 3157.455 | +0.60% | 0.20% / 0.93% |
| 1,536 | Full edit (s) | 42.245 | 40.894 | −3.20% | 0.14% / 0.31% |
| 1,536 | DiT (s) | 36.759 | 35.377 | −3.76% | 0.08% / 0.32% |
| 1,536 | Sampled tree peak (GiB) | 7.571 | 5.395 | −28.73% | 0.86% / 0.37% |
| 1,536 | DiT physical peak (GiB) | 7.586 | 5.405 | −28.75% | 1.03% / 2.47% |
| 1,536 | Prefetch wait (ms) | 3160.935 | 3157.963 | −0.09% | 0.31% / 0.65% |

The three lettering prompts used the gallery teapot, seed 777,
warm private vision and VAE caches, six dense PDD evaluations
and FP32 decoding. Every fill used a new empty modulation cache
directory and a fresh unprofiled process. Wall time includes
launch, tensor hashing, the save and exit. File integrity checks
and reopens ran separately. After matched warmups at each length,
the order was ABBA, BAAB, ABBA. Values are medians of three
block medians. Spread is max/min minus one within each arm.
These results cover three requests on one device.

All 12 real-weight projection comparisons matched bitwise
and passed 1,152 sampled FP64 checks. Median operator time
fell 3.24–17.08%. The probes used resident weights. Full edits
streamed weights with prefetch.

| Rows | Projection | A MPSGraph (ms) | B NAX (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,329 | attn.qkv_proj | 20.239 | 19.112 | −5.57% |
| 3,329 | attn.out_proj | 6.404 | 6.197 | −3.24% |
| 3,329 | mlp.fc1 | 26.843 | 25.324 | −5.66% |
| 3,329 | mlp.fc2 | 13.899 | 11.525 | −17.08% |
| 3,456 | attn.qkv_proj | 20.758 | 19.592 | −5.62% |
| 3,456 | attn.out_proj | 6.566 | 6.302 | −4.02% |
| 3,456 | mlp.fc1 | 27.476 | 25.912 | −5.69% |
| 3,456 | mlp.fc2 | 13.911 | 11.738 | −15.62% |
| 3,584 | attn.qkv_proj | 21.500 | 20.269 | −5.72% |
| 3,584 | attn.out_proj | 6.822 | 6.544 | −4.08% |
| 3,584 | mlp.fc1 | 28.422 | 26.596 | −6.43% |
| 3,584 | mlp.fc2 | 14.332 | 12.177 | −15.04% |

Each of the 36 saved entries was reopened in a separate
process. All reopens matched their fill's output, preserved
the full file checksum, inode, size and modification time,
and used indexed NAX at depth two. Each read 59,516,883,008
logical weight bytes. Reopens are excluded from fill timings.

All 19 additional controls matched the pinned outputs. With
seed 43 the same 1,281-token prompt used MPSGraph Q4 on A and
NAX on B. Successful saves at 1,280 kept gathered NAX at depth
two. Both builds kept gathered MPSGraph Q4 with individual
submissions at 1,537 and on blocked writes at 1,281. Disabling
the cache at 1,281 kept gathered NAX at depth two. Text-only
also kept NAX at depth two. B kept indexed NAX at depth zero
on the two-reference save and gathered MPSGraph Q4 at depth
zero on low-memory and 4096² saves. Policy tests cover
unavailable caches.

Swap growth required repeating four timing blocks (one at
1,281, two at 1,408 and one at 1,536). We also repeated
A's initial save, A's 1,280-token control and five reopen
attempts due to swap growth. The largest swap increase was
439,484,416 bytes at 1,408 tokens.
The raw record retains all exclusions. No accepted request
had swap growth or detected native overlap.

Two separate 1,281-token profiles recorded 3161.067 and 3176.685 ms
of host prefetch wait before the first sampling step on A and B.
Both profiles are excluded from the timing comparison.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-fill-q4-v1.json)
