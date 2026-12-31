# Serial projection buffers on long low-memory cache hits

2026-12-31 UTC · [#180](https://github.com/phantom5125/onyx-infer/issues/180)
· 85a4864 · Apple M5 Max 36 GiB · H3 W4S64

The [reopens in #178](../benchmarks/results/m5-max-36gb-long-save-serial-v1.json)
used individual submissions, retained scales and gathered
modulation. At 1,281, 1,408 and 1,536 combined text and vision
tokens, median DiT physical peaks were 7.403, 7.334 and 7.452 GiB.
Hits skip the table projections and their reads. Isolate serial
projection buffer reuse on hits.

## Scope and decision

Compare fresh projection buffers and retained main scales (A)
with the existing serial weight and scale buffers (B). Only
change modulation cache hits with low-memory priority on M5
Max 36 GiB, 1024² output, one 32×32 reference grid, 1,281–1,536
combined tokens, blocking MPSGraph linears, no prefetch and
zero weight cache budget. Preserve gathered BF16 modulation,
individual submissions, bypassed conditioning caches, six dense
PDD evaluations, RNG and FP32 VAE. Keep successful saves, disabled
caching, failed writes, performance priority, buffers, kernel
code, packing and cache formats unchanged.

Require Release CTest and pytest on both builds. Compare streamed
block-zero QKV, attention output, FC1 and FC2 at 3,329, 3,456 and
3,584 rows. Require bitwise equal BF16 results and verified read
traffic. Check 96 finite FP64 dot products per shape with BF16
weights reconstructed from offset-8 W4S64 and FP32 scales.
Require absolute error at most `0.05 + 0.005 * abs(expected)`.

Require a verified private save per build followed by actual
hits. Pin conditioning, embedding, noise, latent, PNG and table
payload hashes. Verify the file checksum, inode, size and
modification time before and after hits. Check 1,208 MPSGraph Q4
calls, 200 vs 1,200 main scale reads in separate profiles and
59,516,883,008 vs 65,538,003,008 logical weight bytes per hit.
Cover 1,280 and 1,537 tokens, seed 43, fresh saves, disabled
caching, failed writes, two references, text-only, performance
and 4096².

After matched warmups use ABBA, BAAB, ABBA with 12 repetitions
per operator block and one per edit block. Compare medians of
three block medians. Retain and repeat swap growth, overlapping
native work, model service activity of at least 0.1 CPU seconds
per request (0.15 at 4096²), or within-arm spread above 5% for
operator, wall or DiT time (max/min minus one).

At every length require lower DiT lifetime peaks in all three
blocks with median savings above both spreads. Allow at most
1% growth in each median wall time, DiT time and sampled
process-tree peak relative to A. Keep A on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-read-serial
for rows in 3329 3456 3584; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-serial
  done
done
```

Follow the [low-memory hit procedure](contract-long-serial-hit.md#reproduction)
with the [lettering prompts](../benchmarks/results/m5-max-36gb-long-save-serial-v1.json),
gallery teapot and seed 777. Prime a private modulation directory
per build with the 1,281-token edit. Reuse the saved table for
the same model and sampling schedule in fresh unprofiled processes.
Include launch, tensor hashing and exit in wall time. Check file
integrity outside the timing interval.

## Episode 1 · 2026-12-31 UTC · PROMOTED

DiT physical peaks fell 1.20–1.28 GiB (16.05–17.23%) and sampled
process-tree peaks fell 1.21–1.23 GiB (16.40–16.60%). Full edits
took 2.33–2.44 s less (5.12–5.38%) and DiT time fell 6.51–6.73%.
All four metrics improved in all nine interleaved blocks. Each
median reduction exceeded the corresponding spread of both builds.

All 36 timed hits matched the pinned conditioning, embedding,
noise, latent, PNG and table payload hashes. Each issued 1,208
MPSGraph Q4 calls with individual submissions. Logical weight
reads rose from 59,516,883,008 to 65,538,003,008 bytes per hit.
Reusing the scale buffer means rereading 6,021,120,000 bytes
across the five later passes. Physical storage traffic depends
on the OS file cache. Sampling can miss short peaks. These
results cover three requests on one device.

| Tokens | Metric | A retained scales | B serial buffers | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 44.704 | 42.300 | −5.38% | 0.93% / 0.60% |
| 1,281 | DiT (s) | 35.446 | 33.062 | −6.73% | 0.92% / 0.43% |
| 1,281 | Sampled tree peak (GiB) | 7.322 | 6.106 | −16.60% | 1.40% / 0.12% |
| 1,281 | DiT physical peak (GiB) | 7.381 | 6.160 | −16.54% | 1.00% / 1.09% |
| 1,408 | Full edit (s) | 45.439 | 43.110 | −5.12% | 0.42% / 0.18% |
| 1,408 | DiT (s) | 35.993 | 33.597 | −6.66% | 0.18% / 0.39% |
| 1,408 | Sampled tree peak (GiB) | 7.377 | 6.168 | −16.40% | 0.58% / 0.09% |
| 1,408 | DiT physical peak (GiB) | 7.418 | 6.140 | −17.23% | 1.02% / 2.73% |
| 1,536 | Full edit (s) | 46.860 | 44.421 | −5.20% | 0.25% / 0.59% |
| 1,536 | DiT (s) | 37.162 | 34.743 | −6.51% | 0.17% / 0.44% |
| 1,536 | Sampled tree peak (GiB) | 7.444 | 6.217 | −16.48% | 2.28% / 0.09% |
| 1,536 | DiT physical peak (GiB) | 7.446 | 6.251 | −16.05% | 2.51% / 1.40% |

We compared retained main scales (A) with serial buffer reuse (B).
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

All 12 streamed block-zero projections matched bitwise and passed
1,152 sampled FP64 checks. With 256 alternating warmup calls and
12 repetitions per block, median operator time fell 5.04–10.51%.
B read 12.5% more logical bytes in these isolated probes. A had
already loaded the scales during warmup. At 3,584 rows three
attention output comparisons exceeded 5% spread. We retained
and repeated them.

| Rows | Projection | A retained (ms) | B serial (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,329 | attn.qkv_proj | 25.827 | 23.607 | −8.59% |
| 3,329 | attn.out_proj | 10.015 | 9.301 | −7.13% |
| 3,329 | mlp.fc1 | 34.114 | 31.144 | −8.71% |
| 3,329 | mlp.fc2 | 17.713 | 15.852 | −10.51% |
| 3,456 | attn.qkv_proj | 26.457 | 24.170 | −8.64% |
| 3,456 | attn.out_proj | 9.953 | 9.185 | −7.72% |
| 3,456 | mlp.fc1 | 34.406 | 31.863 | −7.39% |
| 3,456 | mlp.fc2 | 17.706 | 15.924 | −10.06% |
| 3,584 | attn.qkv_proj | 27.147 | 24.830 | −8.54% |
| 3,584 | attn.out_proj | 12.080 | 11.472 | −5.04% |
| 3,584 | mlp.fc1 | 35.660 | 32.707 | −8.28% |
| 3,584 | mlp.fc2 | 18.136 | 16.349 | −9.85% |

Separate 1,281-token profiles counted 1,200 main weight reads
on both builds. Main scale reads rose from 200 to 1,200. Every
one of the 200 projections loaded its scales once on A and
six times on B. The extra 6,021,120,000 logical bytes agree
with the difference in every timed hit. The profiles reported
peak weight payloads of 1,504,345,152 bytes on A and 295,927,808
bytes on B. Both profiles ran outside the timed series.

The two private tables retained their checksums, inodes, sizes
and modification times through all 36 timed hits.

All 21 additional controls matched pinned outputs. Seed 43 at
1,281 tokens matched the logical read volume for seed 777.
Both builds reused buffers and indexed the table on hits at
1,280 tokens. Fresh saves at 1,281 and 1,536 kept serial reuse
and gathered modulation. Hits at 1,537 and disabled caching
and blocked writes at 1,281 retained scales and gathered rows.
B also retained scales on two-reference and 4096² hits. Text-only
kept serial reuse. A performance hit on B kept indexed NAX at
depth two. Policy tests cover unavailable caches.

Swap growth required repeating two timing blocks at 1,408
tokens. We also repeated B's initial save due to swap growth.
The largest swap increase was 258,473,984 bytes at 1,408 tokens.
The raw data retains excluded attempts. No accepted sample
had swap growth or detected native overlap.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-read-serial-v1.json)
