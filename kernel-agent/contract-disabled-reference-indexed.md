# Indexed modulation on low-memory edits with caching disabled

2026-12-28 UTC · [#152](https://github.com/phantom5125/onyx-infer/issues/152)
· 03dc00e · Apple M5 Max 36 GiB · H3 W4S64

The [serial reuse study](../benchmarks/results/m5-max-36gb-serial-disabled-reference-v1.json)
spent 37.359 of 46.574 s in DiT at 1,186 conditioning tokens
and 37.928 of 47.257 s at 1,280. Its reuse arm still expanded six
BF16 modulation tensors per block when caching was disabled.

## Scope and gates

Compare A (gather) with B (index the compact table directly in
both norms and gated residuals). Limit the change to low-memory
priority, explicit `--no-modulation-cache`, one 32×32 reference
grid, 1024² output and up to 1,280 text and vision tokens.
Keep serial projection buffers, depth zero, 1,208 MPSGraph Q4
calls, zero weight budget, no prefetch, 91,680,082,496 logical
bytes, six dense PDD evaluations, RNG, bypassed conditioning
caches and FP32 VAE. Compute modulation before sampling with
disabled status and no modulation file access. No new buffers,
options or cache formats.

Require Release CTest and pytest on both builds. Require identical
BF16 words in four outputs and lower isolated medians at five
shapes. Match pinned conditioning, noise, embeddings, latent
and PNG. Verify 1,200 main scale reads in separate profiles.
Check 1,229 and 1,281 tokens, seed 43, two references, 4096²,
successful writes and reopens, failed writes, performance and
text-only. Preserve all paths outside scope.

Time the four serial reuse requests with unprofiled fresh children.
Use the gallery teapot, seed 42 at 1,100 tokens and seed 777 for
the 1,185, 1,186 and 1,280-token lettering prompts. Include launch,
tensor hashing and exit. After matched warmups rotate ABBA, BAAB,
ABBA with 100 repetitions per operator block and one per edit
block. Retain and repeat swap growth, native overlap, model server
CPU time of at least 0.1 s (0.15 at 4K) and operator, wall or DiT
block-median spread above 5% in either arm (max/min minus one).
Require lower wall and DiT time in every block with median savings
above both arm spreads and at most 1% growth in either median
physical peak (sampled process tree and DiT) at each length.
Evaluate the short and long ranges separately. Keep gathering
for any range without evidence at both endpoints.

## Reproduction

Build two Release binaries with an identical Metal library.
Use the requests from the serial reuse study.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label disabled-index
for rows in 3148 3233 3234 3277 3328; do
  .build/onyx-dit-modulation-probe "$rows"
done
```

## Episode 1 · 2026-12-28 UTC · PROMOTED

Across the four requests, wall time fell 2.77–3.04% and DiT
time fell 3.40–3.82%. All 12 interleaved blocks reduced both times.
Median savings exceeded the larger arm spread at every length.
Sampled process-tree peaks fell 3.19–3.66%. DiT physical peaks
fell 3.29–4.55%. Sampling may miss brief peaks. Storage and file
cache state can affect timing.

| Tokens | Metric | A gather | B index | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,100 | Full edit (s) | 45.208 | 43.953 | −2.77% | 0.14% / 0.42% |
| 1,100 | DiT (s) | 36.233 | 35.000 | −3.40% | 0.13% / 0.31% |
| 1,100 | Sampled tree peak (GiB) | 6.090 | 5.896 | −3.19% | 0.49% / 0.02% |
| 1,100 | DiT physical peak (GiB) | 6.053 | 5.854 | −3.29% | 1.27% / 0.48% |
| 1,185 | Full edit (s) | 46.170 | 44.864 | −2.83% | 0.45% / 0.96% |
| 1,185 | DiT (s) | 36.996 | 35.685 | −3.54% | 0.29% / 0.57% |
| 1,185 | Sampled tree peak (GiB) | 6.156 | 5.931 | −3.66% | 1.06% / 0.23% |
| 1,185 | DiT physical peak (GiB) | 6.163 | 5.894 | −4.36% | 3.13% / 0.25% |
| 1,186 | Full edit (s) | 46.304 | 44.973 | −2.87% | 0.50% / 0.31% |
| 1,186 | DiT (s) | 37.090 | 35.778 | −3.54% | 0.63% / 0.07% |
| 1,186 | Sampled tree peak (GiB) | 6.136 | 5.930 | −3.36% | 0.37% / 0.03% |
| 1,186 | DiT physical peak (GiB) | 6.131 | 5.872 | −4.22% | 0.62% / 0.47% |
| 1,280 | Full edit (s) | 46.913 | 45.487 | −3.04% | 0.29% / 0.33% |
| 1,280 | DiT (s) | 37.628 | 36.190 | −3.82% | 0.15% / 0.09% |
| 1,280 | Sampled tree peak (GiB) | 6.176 | 5.967 | −3.39% | 0.30% / 0.00% |
| 1,280 | DiT physical peak (GiB) | 6.208 | 5.926 | −4.55% | 1.17% / 0.57% |

All four BF16 outputs were bitwise identical at all five shapes.
The probe measures two norms and two gated residuals with the
same modality tags as the corresponding edit. Gathered bytes
measure expanded tensors per block. Physical peaks are measured separately.
B produces no expanded modulation tensors. We repeated the
3,277 and 3,328-row trials after B spread reached 5.18% and
6.05%, respectively.

| Rows | Gathered output (MiB) | A gather (ms) | B index (ms) | Change | Spread A / B |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3,148 | 193.676 | 11.003 | 7.715 | −29.88% | 1.21% / 4.05% |
| 3,233 | 198.905 | 11.280 | 7.751 | −31.29% | 1.92% / 2.76% |
| 3,234 | 198.967 | 11.207 | 7.753 | −30.82% | 0.58% / 0.63% |
| 3,277 | 201.612 | 11.362 | 7.777 | −31.55% | 0.32% / 2.31% |
| 3,328 | 204.750 | 11.666 | 7.610 | −34.77% | 2.54% / 3.52% |

Every timed edit matched the pinned conditioning, embeddings,
noise, latent and PNG. All 19 controls passed. Profiles at 1,186
tokens verified 1,200 main scale reads and 1,200 main weight
reads in both builds with no prefetch wait. Both arms reused
serial buffers and read 91,680,082,496 logical weight bytes
per timed edit across 1,208 MPSGraph Q4 calls at depth zero.

The midpoint and changed seed used indexed modulation on B.
Saves and reopens stayed indexed. Reopens preserved the checksum,
size, inode and modification time of the saved file. Blocked
writes, 1,281 tokens, two references and 4096² kept gathered
modulation. The performance control kept NAX at depth one with
lazy tables and gathered modulation. Text-only kept its serial
path. Policy tests also cover unavailable caches.

Swap growth interrupted seven timed blocks. We repeated each
affected block in full and retained the partial attempts.

| Tokens | Block | Arm with growth | Swap increase (bytes) |
| ---: | ---: | --- | ---: |
| 1,100 | 1 | B | 327,680 |
| 1,185 | 1 | A | 131,072 |
| 1,186 | 2 | A | 389,218,304 |
| 1,280 | 1 | A | 327,680 |
| 1,280 | 2 | B | 327,680 |
| 1,280 | 2 | B | 458,752 |
| 1,280 | 3 | A | 5,963,776 |

We also repeated the A weight profile (+10,878,976 bytes) and
the B seed-43 control (+1,245,184 bytes) after swap growth.
No accepted edit had swap growth or detected native overlap.

[Measurements and exclusions](../benchmarks/results/m5-max-36gb-disabled-reference-indexed-v1.json)
