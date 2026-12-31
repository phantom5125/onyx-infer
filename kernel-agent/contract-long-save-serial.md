# Serial projection buffers on long low-memory cache fills

2026-12-31 UTC · [#178](https://github.com/phantom5125/onyx-infer/issues/178)
· 860a998 · Apple M5 Max 36 GiB · H3 W4S64

The [low-memory control in #176](../benchmarks/results/m5-max-36gb-long-fill-depth-v1.json)
took 49.947 s at 1,281 combined text and vision tokens. DiT took
40.531 s and peaked at 7.362 GiB. At 1,280 tokens the runtime
changes both projection buffers and modulation. Isolate the
buffer change at fixed gathered BF16 modulation.

## Scope and decision

Compare retained main scales and fresh projection buffers (A)
with the existing serial weight and scale buffers (B). Limit
the change to successful modulation saves on M5 Max 36 GiB,
low-memory priority, 1024² output, one 32×32 reference grid,
1,281–1,536 combined tokens, blocking MPSGraph linears, no
prefetch and zero weight cache budget. Preserve individual
submissions, gathered modulation, six dense PDD evaluations,
RNG, bypassed vision and VAE caches and FP32 VAE. Keep cache
hits, disabled caching, failed writes, other priorities,
packing, cache formats, kernels and buffer sizes unchanged.

Require Release CTest and pytest on both builds. Compare real
block-zero QKV, attention output, FC1 and FC2 at 3,329, 3,456
and 3,584 rows including streamed reads. Require bitwise equal
BF16 outputs and 96 finite FP64 checks per shape with absolute
error at most `0.05 + 0.005 * abs(expected)`. Reconstruct BF16
weights using offset-8 W4S64 and FP32 scales. Verify weight and
scale traffic. Report operator timing separately.

Verify 1,208 MPSGraph Q4 calls per fill and 200 vs 1,200 main
scale reads in separate profiles. Require 85,658,962,496 vs
91,680,082,496 logical weight bytes. Check conditioning,
embedding, noise, latent, PNG and table payload hashes against
pinned results. Reopen all 36 timed saves separately. Verify
exact outputs, hits, file checksum, inode, size and modification
time. Cover 1,280 and 1,537 tokens, seed 43, disabled caching,
failed saves, two references, text-only, performance and 4096².

After matched warmups, rotate ABBA, BAAB, ABBA with 12 repetitions
per operator block and one per edit block. Compare medians of
three block medians. Retain and repeat swap growth, overlapping
native work, model service activity of at least 0.1 CPU seconds
per request (0.15 at 4096²) and within-arm spread above 5% for
operator, wall or DiT time (max/min minus one).

At each length require lower DiT physical peaks in all three
blocks with median savings above both spreads. Allow at most
1% growth in each median wall time, DiT time and sampled
process-tree peak relative to A. Keep A on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-save-serial
for rows in 3329 3456 3584; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-serial
  done
done
```

Follow the [low-memory fill procedure](contract-long-serial-fill.md#reproduction)
with the [lettering prompts](../benchmarks/results/m5-max-36gb-long-fill-depth-v1.json),
gallery teapot and seed 777. Start a fresh unprofiled process
with an empty private modulation directory per timed edit. Include
launch, tensor hashing, the save and exit in wall time. Verify
file integrity and reopen outside the fill timing interval.

## Episode 1 · 2026-12-31 UTC · PROMOTED

DiT physical peaks fell 1.19–1.29 GiB (15.71–17.35%) and sampled
process-tree peaks fell 1.23–1.24 GiB (16.42–16.74%). Full edits
took 2.58–2.66 s less (4.92–5.23%) and DiT time fell 6.14–6.28%.
All four metrics improved in all nine interleaved blocks. Each
median reduction exceeded the corresponding spread of both builds.

All 36 timed saves matched the pinned conditioning, embedding,
noise, latent, PNG and table payload hashes. Each issued 1,208
MPSGraph Q4 calls with individual submissions and gathered
modulation. Logical weight reads rose from 85,658,962,496 to
91,680,082,496 bytes per fill. Reusing the scale buffer means
rereading 6,021,120,000 bytes across the five later passes.
Physical storage traffic depends on the OS file cache.
Sampling can miss short peaks. These results cover three
requests on one device.

| Tokens | Metric | A retained scales | B serial buffers | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,281 | Full edit (s) | 50.128 | 47.506 | −5.23% | 0.58% / 0.35% |
| 1,281 | DiT (s) | 40.716 | 38.171 | −6.25% | 0.09% / 0.17% |
| 1,281 | Sampled tree peak (GiB) | 7.414 | 6.173 | −16.74% | 0.15% / 0.37% |
| 1,281 | DiT physical peak (GiB) | 7.457 | 6.163 | −17.35% | 2.49% / 1.82% |
| 1,408 | Full edit (s) | 51.191 | 48.529 | −5.20% | 0.54% / 0.19% |
| 1,408 | DiT (s) | 41.480 | 38.873 | −6.28% | 0.10% / 0.26% |
| 1,408 | Sampled tree peak (GiB) | 7.464 | 6.239 | −16.42% | 1.16% / 0.29% |
| 1,408 | DiT physical peak (GiB) | 7.488 | 6.261 | −16.39% | 0.57% / 0.36% |
| 1,536 | Full edit (s) | 52.438 | 49.860 | −4.92% | 0.05% / 0.63% |
| 1,536 | DiT (s) | 42.525 | 39.912 | −6.14% | 0.15% / 0.67% |
| 1,536 | Sampled tree peak (GiB) | 7.536 | 6.298 | −16.43% | 1.05% / 0.28% |
| 1,536 | DiT physical peak (GiB) | 7.546 | 6.361 | −15.71% | 0.87% / 0.69% |

We compared retained main scales (A) with serial buffer reuse (B).
Both builds used the gallery teapot, lettering prompts, seed 777,
six dense PDD evaluations and FP32 VAE. Low-memory mode bypassed
the vision and reference VAE caches. Each edit started a fresh
unprofiled process with an empty modulation directory. Wall time
includes launch, tensor hashing, the save and exit. File checks,
reopens and weight profiles ran separately.

After matched warmups at each length, the order was ABBA, BAAB,
ABBA. Values are medians of three block medians. Spread is
max/min minus one within each arm.

All 12 streamed block-zero projections matched bitwise and passed
1,152 sampled FP64 checks. With 256 alternating warmup calls
and 12 repetitions per block, median operator time fell
4.74–9.69%. B read 12.5% more logical bytes in these isolated
probes. The baseline had already loaded its scales during warmup.
The probe excludes other layers and modulation table preparation.
Five attention output comparisons exceeded 5% spread, three at
3,329 rows and two at 3,456. We retained and repeated them.

| Rows | Projection | A retained (ms) | B serial (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,329 | attn.qkv_proj | 25.617 | 23.583 | −7.94% |
| 3,329 | attn.out_proj | 10.176 | 9.436 | −7.27% |
| 3,329 | mlp.fc1 | 34.146 | 31.349 | −8.19% |
| 3,329 | mlp.fc2 | 17.836 | 16.177 | −9.30% |
| 3,456 | attn.qkv_proj | 26.103 | 23.943 | −8.27% |
| 3,456 | attn.out_proj | 11.247 | 10.600 | −5.75% |
| 3,456 | mlp.fc1 | 34.705 | 31.910 | −8.05% |
| 3,456 | mlp.fc2 | 17.995 | 16.251 | −9.69% |
| 3,584 | attn.qkv_proj | 26.778 | 24.733 | −7.64% |
| 3,584 | attn.out_proj | 14.081 | 13.414 | −4.74% |
| 3,584 | mlp.fc1 | 35.780 | 32.910 | −8.02% |
| 3,584 | mlp.fc2 | 18.389 | 16.723 | −9.06% |

Separate 1,281-token profiles counted 1,200 main weight reads
on both builds. Main scale reads rose from 200 to 1,200. Every
one of the 200 projections loaded its scales once on A and
six times on B. The extra 6,021,120,000 logical bytes agree
with the difference in every timed fill. The peak weight payload
reported by the two profiles fell from 1,504,345,152 bytes to
583,758,336 bytes. The profiles ran outside the timed series.

All 36 entries reopened in separate processes. Each hit kept
gathered modulation and retained scales, read 59,516,883,008
logical weight bytes and matched its original latent and PNG.
The checksum, inode, size and modification time stayed unchanged.

All 19 additional controls matched pinned outputs. Seed 43 at
1,281 tokens matched the logical read volume for seed 777.
Both builds reused buffers and indexed the table at 1,280.
Both retained scales and gathered rows at 1,537 and on disabled
caching and blocked writes at 1,281. B also retained scales for
two references and 4096². Text-only kept serial reuse. A performance
save on B kept gathered NAX at depth two. Policy tests cover
unavailable caches.

Swap growth required repeating one timing block each at 1,281 and
1,408 tokens. We also repeated A's initial save, 1,280-token
control, seed-43 control and profile, and one B reopen at 1,536.
The largest swap increase was 404,553,728 bytes at 1,280.
The raw data retains excluded attempts. No accepted sample
had swap growth or detected native overlap.

[Raw measurements and hashes](../benchmarks/results/m5-max-36gb-long-save-serial-v1.json)
