# Indexed modulation for long edits with caching disabled

2027-01-01 UTC · [#188](https://github.com/phantom5125/onyx-infer/issues/188)
· 57d256b · Apple M5 Max 36 GiB · H3 W4S64

With `--no-modulation-cache`, the [serial edits in #186](../benchmarks/results/m5-max-36gb-long-off-serial-v1.json)
took 47.134, 48.270 and 49.544 s at 1,281, 1,408 and 1,536
combined text and vision tokens. DiT took 37.814, 38.624 and
39.719 s and peaked at 6.181, 6.228 and 6.356 GiB. Compare
gathering six expanded BF16 tensors per block (A) with directly
indexing the compact table in both norms and gated residuals (B).

## Scope and decision

Change only low-memory edits with modulation caching explicitly
disabled at 1,281–1,536 combined tokens. Require M5 Max 36 GiB,
one 32×32 reference grid, 1024² output, blocking MPSGraph linears,
no prefetch and zero weight cache budget. Preserve serial buffers,
individual submissions, eager modulation, bypassed conditioning
caches, dense attention, RNG, six PDD evaluations and FP32 VAE.
Keep hits, saves, failed writes, unavailable caches, performance
priority and other shapes unchanged. No changes to kernels,
packing, cache format, buffer sizes or user options.

Require Release CTest and pytest on both builds. Check all four
BF16 outputs bitwise at 3,329, 3,456 and 3,584 rows. Require a
lower isolated median time at each shape. Report avoided
intermediate bytes separately from physical peaks.

Require disabled status, no modulation file access or creation,
no lazy production, 1,208 MPSGraph Q4 calls and 91,680,082,496
logical weight bytes per timed edit. Verify 1,200 main scale
reads per build in separate profiles. Pin conditioning, embedding,
noise, latent and PNG hashes. Cover 1,280 and 1,537 tokens,
seed 43, blocked writes, two references, text-only, 4096² and
performance. Verify saves and reopens at 1,281 and 1,536 tokens,
including table payload, file checksum, inode, size and mtime.

After matched warmups rotate ABBA, BAAB, ABBA with 100 repetitions
per operator block and one per edit block. Compare medians of
three block medians. Retain and repeat swap growth, overlapping
native work, model service activity of at least 0.1 CPU seconds
per request (0.15 at 4096²), or within-arm spread above 5% for
operator, wall or DiT time (max/min minus one).

Require lower wall and DiT times in all three blocks at each
length with median gains above both corresponding spreads.
Allow at most 1% growth in each median physical peak (sampled
process tree and DiT). Keep gathered rows on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.
Probe five label tokens, 1,026 vision and delimiter tokens,
250, 377 or 505 prompt tokens and 1,024 patches each for
reference and target.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-off-index
for rows in 3329 3456 3584; do
  .build/onyx-dit-modulation-probe "$rows"
done
```

Follow the [serial edit procedure](contract-long-off-serial.md#reproduction)
with the [lettering prompts](../benchmarks/results/m5-max-36gb-long-off-serial-v1.json),
gallery teapot and seed 777. Use a fresh unprofiled process per
edit. Include launch, tensor hashing and exit in wall time.
Set `ONYX_DIT_WEIGHT_PROFILE=1` only on a separate 1,281-token
edit per build.

## Episode 1 · 2027-01-01 UTC · PROMOTED

Full edits took 1.41–1.60 s less (2.99–3.25%) and DiT time fell
3.78–3.97%. Sampled process-tree peaks fell 210–231 MiB
(3.31–3.62%) and DiT physical peaks fell 310–332 MiB (4.87–5.10%).
All four metrics improved in all nine interleaved blocks.
Each median reduction exceeded the corresponding spread of
both builds. Sampling can miss brief peaks.

All 36 timed edits matched the pinned conditioning, embedding,
noise, latent and PNG hashes. Both builds reused
serial projection buffers, issued 1,208 MPSGraph Q4 calls with
individual submissions and read 91,680,082,496 logical weight
bytes per edit. Results cover three requests on one device.

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 47.177 | 45.767 | −2.99% | 0.85% / 0.35% |
| 1,281 | DiT (s) | 37.860 | 36.403 | −3.85% | 0.33% / 0.23% |
| 1,281 | Sampled tree peak (GiB) | 6.188 | 5.984 | −3.31% | 0.56% / 0.52% |
| 1,281 | DiT physical peak (GiB) | 6.226 | 5.922 | −4.87% | 1.75% / 0.20% |
| 1,408 | Full edit (s) | 48.246 | 46.677 | −3.25% | 0.32% / 1.16% |
| 1,408 | DiT (s) | 38.598 | 37.138 | −3.78% | 0.25% / 0.53% |
| 1,408 | Sampled tree peak (GiB) | 6.242 | 6.016 | −3.62% | 1.67% / 0.03% |
| 1,408 | DiT physical peak (GiB) | 6.274 | 5.958 | −5.04% | 2.05% / 0.36% |
| 1,536 | Full edit (s) | 49.616 | 48.016 | −3.22% | 0.49% / 0.08% |
| 1,536 | DiT (s) | 39.708 | 38.131 | −3.97% | 0.26% / 0.22% |
| 1,536 | Sampled tree peak (GiB) | 6.294 | 6.086 | −3.31% | 0.79% / 0.21% |
| 1,536 | DiT physical peak (GiB) | 6.352 | 6.028 | −5.10% | 1.63% / 0.00% |

We compared gathered rows (A) with direct indexing (B).
Both builds used the gallery teapot, lettering prompts, seed 777,
six dense PDD evaluations and FP32 VAE. Low-memory mode bypassed the vision and reference
VAE caches. Each edit started a fresh unprofiled process. Wall
time includes launch, tensor hashing and exit. Weight profiles
ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

All four BF16 outputs matched bitwise at each shape, covering
222,974,976 values per variant. Median modulation time fell
36.09–36.73%. The probe excludes attention, projections and weight
streaming.

Direct indexing avoids six expanded BF16 outputs of shape
`[rows, 5376]` per block. The last column counts their combined
size from the tensor shapes. Physical peaks are measured separately
on full edits and depend on which allocations overlap.

| Rows | A gathered (ms) | B indexed (ms) | Change | Avoided BF16 outputs (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 3,329 | 12.741 | 8.143 | −36.09% | 204.812 |
| 3,456 | 13.102 | 8.290 | −36.73% | 212.625 |
| 3,584 | 13.539 | 8.620 | −36.33% | 220.500 |

Separate 1,281-token profiles counted 1,200 main weight reads
and 1,200 main scale reads on each build. These accounted for
57,802,752,000 and 7,225,344,000 bytes respectively.

All 36 timed requests reported `disabled`, an unset cache
directory, no pruning and no lazy modulation. The Python driver
omits the cache argument and the native loader returns before
file lookup when the directory is empty. The test wrapper set
the default to a private unused path and checked it stayed absent.

All 19 controls and four separate cache reopens matched pinned
outputs. With seed 43 and 1,281 tokens, A gathered modulation
rows and B used indexing. Both builds reused buffers and indexed
tables at 1,280 and retained scales with gathered rows at 1,537.
Both reused buffers with indexed modulation on saves and hits
at 1,281 and 1,536. Reopens preserved file checksums, inodes,
sizes and modification times. Blocked writes retained scales.
Policy tests also cover unavailable caches. Text-only kept
serial reuse. The two-reference and 4096² controls on B retained
scales and gathered rows. Performance priority on B used lazy modulation,
gathered rows and NAX at depth two.

Swap growth required repeating five timing blocks, two each at
1,281 and 1,408 tokens and one at 1,536. We also repeated a
1,281-token save on A after swap growth.
The raw data retains excluded attempts. No accepted sample
had swap growth or detected native overlap.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-off-index-v1.json)
