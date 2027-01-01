# Serial buffers for long edits with modulation caching disabled

2027-01-01 UTC · [#186](https://github.com/phantom5125/onyx-infer/issues/186)
· 10a4e6a · Apple M5 Max 36 GiB · H3 W4S64

At 1,281 combined text and vision tokens, the two
[disabled-cache controls in #184](../benchmarks/results/m5-max-36gb-long-save-index-v1.json)
took 49.191 and 49.481 s. DiT took 39.960 and 40.145 s and
peaked at 7.323 and 7.480 GiB. These individual controls used
retained scales and gathered rows. Test whether serial reuse
can reduce this peak with the same modulation path.

## Scope and decision

Compare A (retain main scales and use fresh projection buffers)
with B (reuse the two existing serial weight and scale buffers).
Only change explicit `--no-modulation-cache` with low-memory
priority, 1,281–1,536 combined tokens, one 32×32 reference grid,
1024² output, blocking MPSGraph linears, no prefetch and zero
weight cache budget on M5 Max 36 GiB. Preserve eager table
computation, gathered BF16 modulation, individual submissions,
bypassed conditioning caches, dense attention, RNG, six PDD
evaluations and FP32 VAE. Preserve hits, saves, failed writes,
unavailable caches, performance priority and other shapes.
No new buffers, packing changes, kernel changes or flags.

Require Release CTest and pytest on both builds. Check real
block-zero QKV, attention output, FC1 and FC2 at 3,329, 3,456
and 3,584 rows including streamed reads. Require bitwise BF16
equality and 96 finite FP64 checks per shape within
`0.05 + 0.005 * abs(expected)` using offset-8 W4S64 with FP32
scales and BF16-rounded weights. Verify bytes read. Isolated
timings are diagnostic.

Require disabled status, no modulation cache access or creation,
no lazy table production, 1,208 MPSGraph Q4 calls and 85,658,962,496
vs 91,680,082,496 logical weight bytes per timed edit. Verify
200 vs 1,200 main scale reads in separate profiles. Pin conditioning,
embedding, noise, latent and PNG hashes. Cover 1,280 and 1,537
tokens, seed 43, cache hits, successful saves, blocked writes,
two references, text-only, 4096² and performance mode.

After matched warmups rotate ABBA, BAAB, ABBA with 12 repetitions
per operator block and one per edit block. Compare medians of
three block medians. Retain and repeat swap growth, overlapping
native work, model service activity of at least 0.1 CPU seconds
per request (0.15 at 4096²), or within-arm spread above 5% for
operator, wall or DiT time (max/min minus one).

Require a lower DiT physical peak in all three blocks at each
length with median savings above both spreads. Allow at most
1% growth in median wall time, DiT time and sampled process-tree
peak at each length. Keep retained scales on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-off-serial
for rows in 3329 3456 3584; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-serial
  done
done
```

Follow the [disabled-cache procedure](contract-serial-disabled-reference.md#reproduction)
with the [lettering prompts](../benchmarks/results/m5-max-36gb-long-save-index-v1.json)
at 1,281, 1,408 and 1,536 tokens, gallery teapot and seed 777.
Use a fresh unprofiled process per edit. Include launch, tensor
hashing and exit in wall time. Set `ONYX_DIT_WEIGHT_PROFILE=1`
only on a separate 1,281-token edit per build.

## Episode 1 · 2027-01-01 UTC · PROMOTED

DiT physical peaks fell 1.17–1.26 GiB (15.59–16.78%) and sampled
process-tree peaks fell 1.21–1.23 GiB (16.33–16.48%).
Full edits took 2.10–2.30 s less (4.17–4.44%) and DiT time fell
5.19–5.32%. All four metrics improved in all nine interleaved
blocks. Each median reduction exceeded the corresponding spread
of both builds. Sampling can miss brief peaks.

All 36 timed edits matched pinned conditioning, embedding,
noise, latent and PNG hashes. Each ran 1,208 MPSGraph Q4 calls
with individual submissions and used gathered modulation.
Logical weight reads rose from 85,658,962,496 to 91,680,082,496
bytes per edit. Rereading main scales across the five later
passes adds 6,021,120,000 bytes. Physical storage traffic and
latency depend on the OS file cache. Results cover three
requests on one device.

| Tokens | Metric | A retained scales | B serial buffers | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 49.300 | 47.134 | −4.39% | 0.60% / 0.33% |
| 1,281 | DiT (s) | 39.913 | 37.814 | −5.26% | 0.72% / 0.34% |
| 1,281 | Sampled tree peak (GiB) | 7.387 | 6.179 | −16.35% | 0.43% / 0.21% |
| 1,281 | DiT physical peak (GiB) | 7.369 | 6.181 | −16.12% | 1.98% / 1.00% |
| 1,408 | Full edit (s) | 50.372 | 48.270 | −4.17% | 0.17% / 0.42% |
| 1,408 | DiT (s) | 40.794 | 38.624 | −5.32% | 0.15% / 0.46% |
| 1,408 | Sampled tree peak (GiB) | 7.455 | 6.227 | −16.48% | 0.18% / 0.53% |
| 1,408 | DiT physical peak (GiB) | 7.484 | 6.228 | −16.78% | 1.47% / 2.99% |
| 1,536 | Full edit (s) | 51.848 | 49.544 | −4.44% | 0.85% / 0.46% |
| 1,536 | DiT (s) | 41.891 | 39.719 | −5.19% | 1.08% / 0.34% |
| 1,536 | Sampled tree peak (GiB) | 7.516 | 6.288 | −16.33% | 0.76% / 1.57% |
| 1,536 | DiT physical peak (GiB) | 7.530 | 6.356 | −15.59% | 0.96% / 3.21% |

We compared retained main scales and fresh projection buffers
(A) with serial buffer reuse (B). Both builds used the gallery
teapot, lettering prompts, seed 777, six dense PDD evaluations
and FP32 VAE. Low-memory mode bypassed the vision and reference
VAE caches. Each edit started a fresh unprofiled process. Wall
time includes launch, tensor hashing and exit. Weight profiles
ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

The 12 block-zero projection pairs matched bitwise in BF16.
All 1,152 sampled products passed the FP64 reference check.
The largest absolute error was 0.114664. The paired probe
alternated 256 warmup calls and included streamed reads. Median
times fell 6.30–9.72%. These isolated timings are diagnostic.

| Rows | Projection | A retained (ms) | B serial (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,329 | attn.qkv_proj | 25.205 | 23.067 | −8.48% |
| 3,329 | attn.out_proj | 8.848 | 8.172 | −7.64% |
| 3,329 | mlp.fc1 | 33.703 | 30.697 | −8.92% |
| 3,329 | mlp.fc2 | 17.757 | 16.030 | −9.72% |
| 3,456 | attn.qkv_proj | 25.997 | 23.704 | −8.82% |
| 3,456 | attn.out_proj | 8.814 | 8.091 | −8.20% |
| 3,456 | mlp.fc1 | 34.332 | 31.424 | −8.47% |
| 3,456 | mlp.fc2 | 17.724 | 16.089 | −9.22% |
| 3,584 | attn.qkv_proj | 26.661 | 24.391 | −8.51% |
| 3,584 | attn.out_proj | 9.554 | 8.952 | −6.30% |
| 3,584 | mlp.fc1 | 35.416 | 32.331 | −8.71% |
| 3,584 | mlp.fc2 | 18.185 | 16.533 | −9.09% |

Separate 1,281-token profiles counted 1,200 main weight reads
on each build. The 200 main projections read scales once on A
and six times on B. Total main scale reads rose from 200 to
1,200 and bytes rose from 1,204,224,000 to 7,225,344,000.
Peak weight payload fell from 1,567,685,184 to 583,758,336
bytes. This counter covers the weight store only.

All 36 timed requests reported `disabled`, an unset cache
directory, no pruning and no lazy modulation. The Python driver
omits the cache argument and the native loader returns before
file lookup when the directory is empty. The test wrapper set
the default to a private unused path and checked it stayed absent.

All 19 controls and four separate cache reopens matched pinned
outputs. At seed 43 and 1,281 tokens, only B reused buffers
with caching disabled. Both builds reused buffers and indexed
tables at 1,280 and retained scales with gathered rows at 1,537.
Both reused buffers with indexed modulation on saves and hits
at 1,281 and 1,536. Reopens preserved file checksums, inodes,
sizes and modification times. Blocked writes retained scales.
Policy tests also cover unavailable caches. Text-only kept
serial reuse. The two-reference and 4096² controls on B kept
retained scales. Performance priority on B used lazy modulation,
gathered rows and NAX at depth two.

Swap growth required repeating five timing blocks, two each at
1,281 and 1,408 tokens and one at 1,536. We also repeated three
A controls, the 1,281-token save and weight profile and the
1,537-token edit.
The raw data retains excluded attempts. No accepted sample
had swap growth or detected native overlap.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-off-serial-v1.json)
