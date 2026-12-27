# Serial buffers for single-reference edits with modulation caching disabled

2026-12-27 · [#147](https://github.com/phantom5125/onyx-infer/issues/147)
· baseline 0791054 · Apple M5 Max 36 GiB · H3 W4S64

The [disabled-cache control](../benchmarks/results/m5-max-36gb-low-memory-long-fill-indexed-v1.json)
took 48.959 s wall and 39.806 s in DiT at 1,186 tokens. Sampled tree
and DiT peaks were 7.346 and 7.314 GiB. Compare A (fresh buffers,
retained scales) with B (reuse the existing private weight and scale
buffers and reread main block scales on later scans).

## Scope and decision

Test explicit `--no-modulation-cache` with low-memory priority, one
32×32 reference grid, at most 1,280 combined tokens, 1024² output,
blocking MPSGraph linears, zero weight cache budget and no prefetch.
Compute tables before sampling. Keep gathered BF16 modulation,
individual submissions, dense attention, RNG, six PDD evaluations,
FP32 VAE and bypassed vision and VAE caches. Preserve text-only
behavior, loaded and successfully saved tables, failed writes,
unavailable caches, performance priority and all other shapes.
No new buffers or flags.

Require Release CTest and pytest. Check real block-zero QKV,
attention output, FC1 and FC2 at 3,148, 3,233, 3,234, 3,277
and 3,328 rows. Require bitwise BF16 parity and verified read
bytes. Compare 96 samples per shape against FP64 products with
BF16-rounded weights within `0.05 + 0.005 * abs(expected)`.
Operator timing includes streamed reads and is diagnostic.
Check lifetime across all six scans, 1,208 MPSGraph Q4 calls
and 85,658,962,496 vs 91,680,082,496 logical weight bytes.
Check 200 vs 1,200 main scale reads on separate profiled edits.
Require disabled status, no modulation file access and no lazy
table production. Match pinned conditioning, embedding, noise,
latent and PNG. Include 1,229 and 1,281 tokens, changed seed,
two references, hits, saves, failed writes, 4K, performance and
text-only controls.

Time 1,100, 1,185, 1,186 and 1,280 tokens. Rotate ABBA, BAAB,
ABBA after excluded warmups with 12 repetitions per operator
block and one per edit block. Compare medians of three block
medians. Exclude swap growth, native overlap and local model
server activity at 0.1 CPU seconds per sample (0.15 at 4096²).
Retain exclusions. Repeat operator or edit series with time
spread over 5% in either arm (max/min minus one). Require lower
wall, DiT time, sampled tree and DiT lifetime physical peaks
in each block at each length and median gains above the larger
corresponding spread. Preserve A on uncertainty.

## Reproduction

Use separate Release binaries with identical Metal libraries.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label serial-disabled
for rows in 3148 3233 3234 3277 3328; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack "blocks.0.$layer" "$rows" --paired-serial
  done
done
```

Use the [seed-42 teapot](../benchmarks/requests/teapot-1024.json)
and [seed-777 lettering requests](../benchmarks/results/m5-max-36gb-long-serial-fill-v1.json)
with the gallery teapot as reference. Launch a fresh unprofiled child
per edit and include launch, tensor hashing and exit. Profile a
separate 1,186-token request per arm with `ONYX_DIT_WEIGHT_PROFILE=1`.

## Episode 1 · 2026-12-27 · PROMOTED

### Projection measurements

| Rows | Projection | A retain (ms) | B reuse (ms) | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3,148 | attn.qkv_proj | 25.258 | 22.987 | −8.99% | 0.90% / 0.54% |
| 3,148 | attn.out_proj | 11.825 | 11.106 | −6.08% | 0.78% / 0.80% |
| 3,148 | mlp.fc1 | 33.482 | 30.318 | −9.45% | 0.81% / 0.21% |
| 3,148 | mlp.fc2 | 17.550 | 15.895 | −9.43% | 1.44% / 1.82% |
| 3,233 | attn.qkv_proj | 25.845 | 23.509 | −9.04% | 1.02% / 0.11% |
| 3,233 | attn.out_proj | 11.398 | 10.758 | −5.62% | 3.18% / 2.54% |
| 3,233 | mlp.fc1 | 34.391 | 31.229 | −9.19% | 2.11% / 0.62% |
| 3,233 | mlp.fc2 | 17.601 | 15.741 | −10.57% | 0.57% / 2.67% |
| 3,234 | attn.qkv_proj | 25.823 | 23.521 | −8.92% | 0.10% / 0.14% |
| 3,234 | attn.out_proj | 11.597 | 10.950 | −5.58% | 1.43% / 0.92% |
| 3,234 | mlp.fc1 | 34.405 | 31.318 | −8.97% | 0.33% / 0.49% |
| 3,234 | mlp.fc2 | 17.696 | 15.725 | −11.14% | 0.50% / 2.84% |
| 3,277 | attn.qkv_proj | 26.085 | 23.706 | −9.12% | 1.12% / 0.32% |
| 3,277 | attn.out_proj | 10.979 | 10.321 | −5.99% | 2.90% / 2.46% |
| 3,277 | mlp.fc1 | 34.382 | 31.455 | −8.51% | 1.01% / 1.04% |
| 3,277 | mlp.fc2 | 17.929 | 16.357 | −8.77% | 0.95% / 1.06% |
| 3,328 | attn.qkv_proj | 26.387 | 24.046 | −8.87% | 0.38% / 0.59% |
| 3,328 | attn.out_proj | 11.771 | 11.111 | −5.61% | 0.50% / 0.43% |
| 3,328 | mlp.fc1 | 34.524 | 31.507 | −8.74% | 0.27% / 0.59% |
| 3,328 | mlp.fc2 | 17.762 | 15.937 | −10.27% | 0.56% / 0.32% |

All 20 real-weight shapes matched bitwise. All 1,920 sampled
FP64 reference checks passed. The largest absolute error was
0.114665. The 3,234-row attention output probe exceeded the 5%
spread limit twice (A/B 9.22% / 10.15% and 8.71% / 9.13%).
The third run passed. Each arm made 72 timed calls per shape.
B streamed the scales with each weight, increasing logical bytes
by 12.5% over the retained-scale probe.

### Complete edits

| Tokens | Metric | A retain | B reuse | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,100 | Full edit (s) | 51.357 | 47.806 | −6.91% | 0.62% / 1.71% |
| 1,100 | DiT (s) | 41.384 | 38.103 | −7.93% | 0.74% / 2.13% |
| 1,100 | Sampled tree peak (GiB) | 7.328 | 6.114 | −16.57% | 1.17% / 1.23% |
| 1,100 | DiT physical peak (GiB) | 7.396 | 6.134 | −17.06% | 0.94% / 0.69% |
| 1,185 | Full edit (s) | 50.726 | 47.616 | −6.13% | 4.85% / 3.97% |
| 1,185 | DiT (s) | 40.861 | 38.052 | −6.87% | 3.94% / 2.84% |
| 1,185 | Sampled tree peak (GiB) | 7.370 | 6.162 | −16.39% | 0.34% / 1.54% |
| 1,185 | DiT physical peak (GiB) | 7.330 | 6.211 | −15.27% | 1.18% / 1.55% |
| 1,186 | Full edit (s) | 48.980 | 46.574 | −4.91% | 0.40% / 0.58% |
| 1,186 | DiT (s) | 39.793 | 37.359 | −6.12% | 0.44% / 0.21% |
| 1,186 | Sampled tree peak (GiB) | 7.357 | 6.132 | −16.66% | 0.17% / 0.16% |
| 1,186 | DiT physical peak (GiB) | 7.363 | 6.152 | −16.44% | 0.65% / 1.47% |
| 1,280 | Full edit (s) | 49.608 | 47.257 | −4.74% | 0.25% / 0.24% |
| 1,280 | DiT (s) | 40.238 | 37.928 | −5.74% | 0.33% / 0.26% |
| 1,280 | Sampled tree peak (GiB) | 7.409 | 6.194 | −16.40% | 0.20% / 0.33% |
| 1,280 | DiT physical peak (GiB) | 7.402 | 6.226 | −15.88% | 1.06% / 1.46% |

All four metrics fell in all 12 interleaved blocks. Each median
gain exceeded the larger arm spread at that length. All 48 timed
edits matched the pinned conditioning, embedding, noise, latent
and PNG. Both builds used gathered modulation, depth zero and
1,208 MPSGraph Q4 calls. The tree sampler can miss short peaks.
Storage and the OS file cache can change the latency tradeoff.

The 1,186-token profiles each recorded 1,200 main weight reads.
Main scale reads rose from 200 to 1,200 and logical DiT bytes from
85,658,962,496 to 91,680,082,496 (+7.03%). Tracked weight payload
peaked at 1,567,685,184 bytes on A and 583,758,336 on B.
The launcher resolved the disabled flag to no path. The native
stage computed the table in memory before sampling and skipped
the disk lookup and save. Each of the six scans used the same
private pair for QKV, attention output, FC1 and FC2. The blocking
MPSGraph execution finishes before either buffer can be refilled.
No borrowed view enters a cache. The existing checks exclude
prefetch, batched graphs, in-flight submissions and NAX.

Swap growth required repeating the A diagnostic (+322,764,800
bytes), blocks one and two at 1,100 tokens (B +1,179,648 and
+3,145,728 bytes) and block three at 1,185 tokens three times
(A +5,373,952, B +327,680 and B +370,081,792 bytes).
Two A controls were also repeated after swap growth at 1,281
tokens (+327,680 bytes) and on a successful save (+1,703,936 bytes).
No accepted edit had swap growth or detected native overlap.

All 19 accepted controls matched pinned outputs. B reused buffers
with gathered modulation at 1,229 tokens and with seed 43. Both
builds indexed the compact table on successful saves and reopens.
Payloads matched across builds. Reopens preserved the complete
file checksum, size, inode and modification time. A blocked save,
1,281 tokens, two references and 4096² kept retained scales.
Performance with caching disabled kept lazy tables and depth one.
Text-only requests kept serial reuse. Policy tests also cover
unavailable caches and equal-area grids with different dimensions.

[Raw samples, prompts, hashes and exclusions](../benchmarks/results/m5-max-36gb-serial-disabled-reference-v1.json)
