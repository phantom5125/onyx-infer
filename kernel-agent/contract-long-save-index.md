# Indexed modulation on long low-memory cache fills

2026-12-31 UTC · [#184](https://github.com/phantom5125/onyx-infer/issues/184)
· 065c63f · Apple M5 Max 36 GiB · H3 W4S64

The [serial fills in #178](../benchmarks/results/m5-max-36gb-long-save-serial-v1.json)
took 47.506, 48.529 and 49.860 s at 1,281, 1,408 and 1,536
combined text and vision tokens. DiT accounted for 38.171,
38.873 and 39.912 s. Each block gathered six expanded BF16
tensors. Compare this path (A) with indexing the same compact
table directly inside both norms and gated residuals (B).

## Scope and decision

Only change successful modulation saves in low-memory mode at
1,281–1,536 combined tokens. Require M5 Max 36 GiB, one 32×32
reference grid, 1024² output, blocking MPSGraph linears, no
prefetch and zero weight cache budget. Preserve serial projection
buffers, depth zero, bypassed conditioning caches, six dense PDD
evaluations, RNG and FP32 VAE. Keep hits, disabled caching,
failed writes, performance priority, kernel code, packing and
cache formats unchanged. No new buffers or user options.

Require Release CTest and pytest on both builds. Verify all four
BF16 outputs bitwise at 3,329, 3,456 and 3,584 rows. Require
lower isolated median time at each shape. Report avoided
intermediate bytes separately from physical peaks.

Require an actual save to a new private directory per request.
Pin conditioning, embedding, noise, latent, PNG and table payload
hashes. Reopen all 36 timed saves in separate processes. Check
indexed hits, matching outputs and unchanged file checksum, inode,
size and modification time. Verify 1,208 MPSGraph Q4 calls,
91,680,082,496 logical weight bytes per fill and 65,538,003,008
per hit. Verify 1,200 main scale reads in separate fill profiles.
Cover 1,280 and 1,537 tokens, seed 43, disabled caching, failed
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
.venv/bin/python tools/native_validate.py --suite contract --label long-save-index
for rows in 3329 3456 3584; do
  .build/onyx-dit-modulation-probe "$rows"
done
```

Follow the [serial fill procedure](contract-long-save-serial.md#reproduction)
with the [lettering prompts](../benchmarks/results/m5-max-36gb-long-save-serial-v1.json),
gallery teapot and seed 777. Start a fresh unprofiled process
with an empty private modulation directory per timed edit. Include
launch, tensor hashing, the save and exit in wall time. Verify
file integrity and reopen outside the fill timing interval.

## Episode 1 · 2027-01-01 UTC · PROMOTED

Full edits took 1.12–1.32 s less (2.33–2.80%) and DiT time fell
3.27–3.66%. Sampled process-tree peaks fell 226–243 MiB
(3.54–3.76%) and DiT physical peaks fell 318–357 MiB (4.89–5.57%).
All four metrics improved in all nine interleaved blocks.
Each median reduction exceeded the corresponding spread of
both builds. Sampling can miss brief peaks.

All 36 timed saves matched the pinned conditioning, embedding,
noise, latent, PNG and table payload hashes. Both builds reused
serial projection buffers, issued 1,208 MPSGraph Q4 calls with
individual submissions and read 91,680,082,496 logical weight
bytes per fill. Results cover three requests on one device.

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 47.094 | 45.777 | −2.80% | 0.20% / 0.31% |
| 1,281 | DiT (s) | 37.793 | 36.421 | −3.63% | 0.28% / 0.32% |
| 1,281 | Sampled tree peak (GiB) | 6.209 | 5.983 | −3.64% | 1.20% / 0.26% |
| 1,281 | DiT physical peak (GiB) | 6.263 | 5.914 | −5.57% | 0.54% / 0.28% |
| 1,408 | Full edit (s) | 48.253 | 47.128 | −2.33% | 1.29% / 0.85% |
| 1,408 | DiT (s) | 38.658 | 37.241 | −3.66% | 0.98% / 0.81% |
| 1,408 | Sampled tree peak (GiB) | 6.240 | 6.019 | −3.54% | 0.18% / 0.24% |
| 1,408 | DiT physical peak (GiB) | 6.292 | 5.967 | −5.16% | 0.53% / 0.21% |
| 1,536 | Full edit (s) | 49.726 | 48.471 | −2.53% | 0.96% / 0.63% |
| 1,536 | DiT (s) | 39.818 | 38.516 | −3.27% | 0.42% / 0.42% |
| 1,536 | Sampled tree peak (GiB) | 6.310 | 6.072 | −3.76% | 0.41% / 0.24% |
| 1,536 | DiT physical peak (GiB) | 6.339 | 6.029 | −4.89% | 0.66% / 0.64% |

We compared gathered rows (A) with direct indexing (B). Both
builds used the gallery teapot, lettering prompts, seed 777,
six dense PDD evaluations and FP32 VAE. Low-memory mode bypassed
the vision and reference VAE caches. Every edit started a fresh
unprofiled process with an empty private modulation directory.
Wall time includes launch, tensor hashing, the save and exit.
File checks, reopens and weight profiles ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

All four BF16 outputs matched bitwise at each shape, covering
222,974,976 values per variant. Median modulation time fell
34.95–36.03%. The probe excludes attention, projections and weight
streaming.

Direct indexing avoids six expanded BF16 outputs of shape
`[rows, 5376]` per block. The last column counts their combined
size from the tensor shapes. Physical peaks are measured separately
on full edits and depend on which allocations overlap.

| Rows | A gathered (ms) | B indexed (ms) | Change | Avoided BF16 outputs (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 3,329 | 12.523 | 8.146 | −34.95% | 204.812 |
| 3,456 | 12.766 | 8.166 | −36.03% | 212.625 |
| 3,584 | 13.280 | 8.518 | −35.86% | 220.500 |

Separate 1,281-token profiles counted 1,200 main weight reads
and 1,200 main scale reads on each build. These accounted for
57,802,752,000 and 7,225,344,000 bytes respectively. Both
profiles ran outside the timed series.

All 36 timed saves reopened in separate processes as indexed
hits with the same outputs. Each hit read 65,538,003,008
logical weight bytes. File checksums, inodes, sizes and
modification times stayed unchanged.

All 19 additional controls matched pinned outputs. With seed 43
at 1,281 tokens, A gathered rows and B indexed the compact table.
Both builds reused buffers and indexed the table on saves at
1,280 tokens. Saves at 1,537, disabled caching at 1,281 and
blocked writes at 1,281 retained scales and gathered rows.
B also retained scales on two-reference and 4096² saves. Text-only
kept serial reuse. A performance save on B used NAX with gathered
modulation at depth two. Policy tests cover unavailable caches.

Swap growth required repeating the second block at 1,281 and
1,408 tokens and a B warmup at 1,408. We also repeated the
baseline weight profile twice after swap growth.
The raw data retains excluded attempts. No accepted sample
had swap growth or detected native overlap.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-save-index-v1.json)
