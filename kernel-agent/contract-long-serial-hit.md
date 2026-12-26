# Serial projection buffers on longer low-memory hits

2026-12-26 · [#135](https://github.com/phantom5125/onyx-infer/issues/135)
· baseline 2040697 · Apple M5 Max 36 GiB · H3 W4S64

The [reopening controls](../benchmarks/results/m5-max-36gb-long-serial-fill-v1.json)
recorded DiT peaks of 7.314 and 7.292 GiB at 1,186 and 1,280
tokens. DiT took 35.056 of 44.194 s and 35.620 of 44.854 s.
A hit skips the table projections and their weight reads. Compare
A (fresh weight buffers and retained scales) against B (reuse
the existing weight and scale buffers) at fixed gathered modulation.

## Scope and decision

Only change modulation cache hits on low-memory 1024²
edits with one 32×32 reference grid at 1,186–1,280 combined
tokens. Require M5 Max 36 GiB, blocking MPSGraph execution,
zero weight cache budget and no prefetch. Preserve depth zero,
dense attention, six PDD evaluations, RNG, bypassed vision and
VAE caches and FP32 VAE. No new runtime buffers or options.
Keep fills, shorter prompts, cache failures and performance policy
unchanged. The compact indexed path stays bounded at 1,185 tokens
for low-memory edits.

Require Release CTest and pytest in both arms. At 3,234, 3,277
and 3,328 rows, compare real block-zero QKV, attention output,
FC1 and FC2 including streamed reads. Require exact BF16 results
and verified weight and scale traffic. Require 96 finite sampled
FP64 dot products per shape with BF16-rounded weights, within
`0.05 + 0.005 * abs(expected)`.

Compare the [pinned lettering inputs and hashes](../benchmarks/results/m5-max-36gb-long-serial-fill-v1.json)
at both endpoints with seed 777 and the gallery teapot. Verify
table checksum, inode, modification time, conditioning, embedding, noise,
latent and PNG. Check 1,208 MPSGraph Q4 calls per hit, 200 vs
1,200 main scale reads and 59,516,883,008 vs 65,538,003,008
logical weight bytes.
Check 1,185, 1,229 and 1,281 tokens, seed 43, two references,
successful fills, performance priority, disabled caching, failed saves and 4096².

Rotate ABBA, BAAB, ABBA with 12 repetitions per operator block
and one per edit block. Compare medians of three block medians.
Exclude native overlap, swap growth and local model server
activity at 0.1 CPU seconds per sample (0.15 at 4096²). Retain
all attempts and repeat series with spread above 5% in either
arm for operator, wall or DiT time (max/min minus one). At each
endpoint require lower DiT lifetime peak in all blocks with
median savings above the larger spread. Allow at most 1% median
growth in wall time, DiT time or sampled process-tree peak.
Keep A on uncertainty.

## Reproduction

Use separate Release builds with identical compiled Metal libraries.
The serial probe warms both arms for 256 alternating calls in total.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-serial-hit
for rows in 3234 3277 3328; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-serial
  done
done
```

Follow the [serial fill procedure](contract-long-serial-fill.md#reproduction)
with a private directory per arm primed by a successful 1,186-token
save. Reopen it for all hits. Set `ONYX_DIT_WEIGHT_PROFILE=1` on
one separate 1,186-token hit per arm to count projection reads.
Exclude profiled requests and one unprofiled warmup per arm at
each endpoint from timing. Use fresh processes and include launch,
tensor hashing and child exit in wall time.

## Episode 1 · 2026-12-26 · PROMOTED

### Streamed projections

| Rows | Projection (N × K) | A (ms) | B (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,234 | QKV (21504 × 5376) | 25.588 | 23.295 | −8.96% |
| 3,234 | Attention output (5376 × 7168) | 11.570 | 10.870 | −6.05% |
| 3,234 | FC1 (28672 × 5376) | 34.052 | 30.925 | −9.18% |
| 3,234 | FC2 (5376 × 14336) | 17.458 | 15.626 | −10.49% |
| 3,277 | QKV (21504 × 5376) | 25.826 | 23.479 | −9.09% |
| 3,277 | Attention output (5376 × 7168) | 9.790 | 9.073 | −7.33% |
| 3,277 | FC1 (28672 × 5376) | 34.243 | 31.076 | −9.25% |
| 3,277 | FC2 (5376 × 14336) | 17.842 | 16.000 | −10.33% |
| 3,328 | QKV (21504 × 5376) | 26.064 | 23.637 | −9.31% |
| 3,328 | Attention output (5376 × 7168) | 12.050 | 11.379 | −5.57% |
| 3,328 | FC1 (28672 × 5376) | 34.463 | 31.382 | −8.94% |
| 3,328 | FC2 (5376 × 14336) | 17.737 | 15.850 | −10.64% |

All 599,470,592 BF16 words agreed. All 1,152 sampled CPU checks
passed (maximum absolute error 0.114665). The first three attention
output trials at 3,234 rows exceeded 5% timing spread. All were
excluded and retained in the raw records. Each timed call includes
streamed reads and a synchronous projection.

### Complete edits

| Tokens | Metric | A retained scales | B serial buffers | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 44.561 | 41.895 | −5.98% | 0.33% / 0.11% |
| 1,186 | DiT (s) | 35.374 | 32.767 | −7.37% | 0.22% / 0.09% |
| 1,186 | Sampled tree peak (GiB) | 7.269 | 6.069 | −16.51% | 0.51% / 0.09% |
| 1,186 | DiT physical peak (GiB) | 7.308 | 6.055 | −17.15% | 0.44% / 1.17% |
| 1,280 | Full edit (s) | 45.148 | 42.677 | −5.47% | 0.74% / 0.21% |
| 1,280 | DiT (s) | 35.888 | 33.386 | −6.97% | 0.79% / 0.21% |
| 1,280 | Sampled tree peak (GiB) | 7.317 | 6.107 | −16.54% | 0.38% / 0.18% |
| 1,280 | DiT physical peak (GiB) | 7.368 | 6.226 | −15.50% | 1.30% / 2.84% |

All six accepted blocks reduced wall time, DiT time and both
physical peaks. The DiT peak reductions exceeded the larger
spread at both endpoints. All 24 timed hits matched the pinned
conditioning, embedding, noise, latent, PNG and table payload
hashes. Both arms used 1,208 MPSGraph Q4 calls per hit.

The two excluded profiles each recorded 1,200 main weight reads.
Main scale reads rose from 200 to 1,200. DiT logical weight bytes
rose from 59,516,883,008 to 65,538,003,008 (+10.12%) per hit.
The [original lifetime checks](contract-serial-reference-fill.md)
still apply. The new range uses the same four blocking projections
after loading the table. Weight shapes and scratch capacities stay
fixed as sequence length changes. No borrowed view enters a cache.

The 1,185-token control on B grew swap by 983,040 bytes and was
repeated.
No accepted edit had swap growth or detected native overlap.

Both builds preserved table checksums, inodes and modification
times across hits. B reused serial buffers at 1,229 tokens and
on seed 43. Both builds kept serial reuse on successful saves at
both endpoints. The 1,185-token hit kept indexed modulation and
reuse. Disabled caching, a blocked save, 1,281 tokens, two images
and 4096² retained scales. The performance hit used indexed NAX
at depth two. All controls matched the pinned hashes.

[Raw samples, controls and exclusions](../benchmarks/results/m5-max-36gb-long-serial-hit-v1.json)
