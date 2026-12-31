# Indexed modulation on long low-memory cache hits

2026-12-31 UTC · [#182](https://github.com/phantom5125/onyx-infer/issues/182)
· 148e8bc · Apple M5 Max 36 GiB · H3 W4S64

The [serial hits in #180](../benchmarks/results/m5-max-36gb-long-read-serial-v1.json)
took 42.300, 43.110 and 44.421 s at 1,281, 1,408 and 1,536
combined text and vision tokens. DiT accounted for 33.062,
33.597 and 34.743 s. Each block gathered six expanded BF16
tensors. Compare this path (A) with indexing the same compact
table directly inside both norms and gated residuals (B).

## Scope and decision

Only change modulation hits in low-memory mode at 1,281–1,536
combined tokens. Require M5 Max 36 GiB, one 32×32 reference grid,
1024² output, blocking MPSGraph linears, no prefetch and zero
weight cache budget. Preserve serial projection buffers, depth
zero, bypassed conditioning caches, six dense PDD evaluations,
RNG and FP32 VAE. Keep successful saves, disabled caching, failed
writes, performance priority, kernel code, packing and cache
formats unchanged. No new buffers or user options.

Require Release CTest and pytest on both builds. Verify all four
BF16 outputs bitwise at 3,329, 3,456 and 3,584 rows. Require
lower isolated median time at each shape. Report avoided
intermediate bytes separately from physical peaks.

Require a verified private save per build followed by actual
hits. Pin conditioning, embedding, noise, latent, PNG and table
payload hashes. Verify file checksums, inodes, sizes and
modification times before and after hits. Check 1,208 MPSGraph Q4
calls and 65,538,003,008 logical weight bytes per timed hit.
Verify 1,200 main scale reads in separate profiles. Cover 1,280
and 1,537 tokens, seed 43, fresh saves, disabled caching, failed
writes, two references, text-only, performance and 4096².

After matched warmups use ABBA, BAAB, ABBA with 100 repetitions
per probe block and one per edit block. Compare medians of
three block medians. Retain and repeat swap growth, overlapping
native work, model service activity of at least 0.1 CPU seconds
per request (0.15 at 4096²), or within-arm spread above 5% for
operator, wall or DiT time (max/min minus one).

At each length require lower wall and DiT times in all three
blocks with median gains above the corresponding spreads of
both builds. Allow at most 1% growth in each median physical
peak (sampled process tree and DiT). Keep gathered modulation
on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.
Probe deterministic inputs with five label tokens, 1,026
vision and delimiter tokens, 250, 377 or 505 prompt tokens,
and 1,024 patches each for reference and target.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-read-index
for rows in 3329 3456 3584; do
  .build/onyx-dit-modulation-probe "$rows"
done
```

Follow the [serial hit procedure](contract-long-read-serial.md#reproduction)
with the [lettering prompts](../benchmarks/results/m5-max-36gb-long-read-serial-v1.json),
gallery teapot and seed 777. Prime a private modulation directory
per build with the 1,281-token edit. Reuse the saved table for
the same model and sampling schedule in fresh unprofiled processes.
Include launch, tensor hashing and exit in wall time. Check file
integrity outside the timing interval.

## Episode 1 · 2026-12-31 UTC · PROMOTED

Full edits took 1.24–1.33 s less (2.97–3.02%) and DiT time fell
3.65–3.77%. Sampled process-tree peaks fell 204–220 MiB
(3.27–3.45%) and DiT physical peaks fell 255–334 MiB (4.04–5.20%).
All four metrics improved in all nine interleaved blocks.
Each median reduction exceeded the corresponding spread of
both builds. Sampling can miss brief peaks.

All 36 timed hits matched the pinned conditioning, embedding,
noise, latent, PNG and table payload hashes. Both builds reused
the serial projection buffers, issued 1,208 MPSGraph Q4 calls
with individual submissions and read 65,538,003,008 logical
weight bytes per hit. Results cover three requests on one device.

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 41.733 | 40.495 | −2.97% | 0.63% / 0.48% |
| 1,281 | DiT (s) | 32.541 | 31.354 | −3.65% | 0.63% / 0.61% |
| 1,281 | Sampled tree peak (GiB) | 6.102 | 5.903 | −3.27% | 0.98% / 0.04% |
| 1,281 | DiT physical peak (GiB) | 6.156 | 5.844 | −5.06% | 2.04% / 0.57% |
| 1,408 | Full edit (s) | 42.785 | 41.505 | −2.99% | 0.24% / 0.30% |
| 1,408 | DiT (s) | 33.344 | 32.086 | −3.77% | 0.40% / 0.40% |
| 1,408 | Sampled tree peak (GiB) | 6.162 | 5.949 | −3.45% | 0.39% / 0.24% |
| 1,408 | DiT physical peak (GiB) | 6.158 | 5.910 | −4.04% | 1.98% / 1.12% |
| 1,536 | Full edit (s) | 44.086 | 42.757 | −3.02% | 0.18% / 0.30% |
| 1,536 | DiT (s) | 34.416 | 33.120 | −3.77% | 0.14% / 0.06% |
| 1,536 | Sampled tree peak (GiB) | 6.217 | 6.002 | −3.45% | 1.69% / 0.03% |
| 1,536 | DiT physical peak (GiB) | 6.271 | 5.945 | −5.20% | 1.46% / 1.01% |

We compared gathered rows (A) with direct indexing (B).
Both builds used the gallery teapot, lettering prompts, seed 777,
six dense PDD evaluations and FP32 VAE. Low-memory mode bypassed
the vision and reference VAE caches. We primed one private
modulation table per build and verified its integrity before and
after each hit. Each edit started a fresh unprofiled process.
Wall time includes launch, tensor hashing, the cache hit and exit.
Priming, file checks and weight profiles ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

All four BF16 outputs matched bitwise at each shape, covering
222,974,976 values. Median modulation time fell 35.24–35.61%.
The probe excludes attention, projections and weight streaming.
At 3,584 rows, three comparisons exceeded 5% timing spread.
We retained and repeated them.

Direct indexing avoids six expanded BF16 outputs of shape
`[rows, 5376]` per block. The last column counts their combined
size from the tensor shapes. Physical peaks are measured separately
on full edits and depend on which allocations overlap.

| Rows | A gathered (ms) | B indexed (ms) | Change | Avoided BF16 outputs (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 3,329 | 12.383 | 7.998 | −35.41% | 204.812 |
| 3,456 | 12.726 | 8.241 | −35.24% | 212.625 |
| 3,584 | 13.118 | 8.446 | −35.61% | 220.500 |

Separate 1,281-token profiles counted 1,200 main weight reads
and 1,200 main scale reads on each build. These accounted for
57,802,752,000 and 7,225,344,000 bytes respectively. Both
profiles ran outside the timed series.

The two private tables retained their checksums, inodes, sizes
and modification times through all 36 timed hits.

All 21 additional controls matched pinned outputs. With seed 43 at
1,281 tokens, A gathered rows and B indexed the compact table.
Both builds reused buffers and indexed the table on hits at
1,280 tokens. Fresh saves at 1,281 and 1,536 kept serial reuse
and gathered modulation. Hits at 1,537 and disabled caching
and blocked writes at 1,281 retained scales and gathered rows.
B also retained scales on two-reference and 4096² hits. Text-only
kept serial reuse. A performance hit on B kept indexed NAX at
depth two. Policy tests cover unavailable caches.

Swap growth required repeating seven timing blocks, one at
1,281 tokens, two at 1,408 and four at 1,536. We also repeated
a B warmup at 1,281. Other swap retries covered A's text-only case,
B's initial save, B's seed-43 hit and B's 1,536-token save.
The largest swap increase was 245,366,784 bytes at 1,408 tokens.
The raw data retains excluded attempts. No accepted sample
had swap growth or detected native overlap.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-read-index-v1.json)
