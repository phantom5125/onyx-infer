# Serial projection buffers on longer low-memory fills

2026-12-25 · [#131](https://github.com/phantom5125/onyx-infer/issues/131)
· baseline 124b06a · Apple M5 Max 36 GiB · H3 W4S64

The [low-memory controls](../benchmarks/results/m5-max-36gb-low-memory-fill-indexed-v1.json)
recorded a 7.502 GiB DiT peak and 39.879 s of DiT in a 49.084 s
fill at 1,186 tokens. At 1,185 tokens the peak was 5.861 GiB.
Both the prompt and two runtime decisions changed. Isolate
A (fresh weight buffers and retained scales) against B (reuse
the existing weight and scale buffers) at fixed gathered modulation.

## Scope and decision

Only change successful modulation saves on low-memory 1024²
edits with one 32×32 reference grid at 1,186–1,280 combined
tokens. Require M5 Max 36 GiB, blocking MPSGraph execution,
zero weight cache budget and no prefetch. Preserve depth zero,
dense attention, six PDD evaluations, RNG, bypassed vision and
VAE caches and FP32 VAE. No new runtime buffers or options.
Keep hits, shorter prompts, cache failures and performance policy
unchanged. The compact indexed path stays bounded at 1,185 tokens
for low-memory edits.

Require Release CTest and pytest in both arms. At 3,234, 3,277
and 3,328 rows, compare real block-zero QKV, attention output,
FC1 and FC2 including streamed reads. Require exact BF16 results
and verified weight and scale traffic. Require 96 finite sampled
FP64 dot products per shape with BF16-rounded weights, within
`0.05 + 0.005 * abs(expected)`.

Compare the [pinned lettering inputs and hashes](../benchmarks/results/m5-max-36gb-long-reference-fill-nax-v1.json)
at both endpoints with seed 777 and the gallery teapot. Verify
table integrity and reopening, conditioning, embedding, noise,
latent and PNG. Check 1,208 MPSGraph Q4 calls per fill, 200 vs
1,200 main scale reads and 6,021,120,000 extra logical bytes.
Check 1,185, 1,229 and 1,281 tokens, seed 43, two references,
performance priority, disabled caching, failed saves and 4096².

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
.venv/bin/python tools/native_validate.py --suite contract --label long-serial-fill
for rows in 3234 3277 3328; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-serial
  done
done
```

Use the [serial fill procedure](contract-serial-reference-fill.md#reproduction)
with a fresh process and empty private modulation directory per
fill. Profile one excluded 1,186-token fill per build and warm
each arm once per endpoint without profiling. Include launch,
tensor hashing and child exit in wall time. Reopen the final
timed directory per build at both endpoints.

## Episode 1 · 2026-12-25 · PROMOTED

### Streamed projections

| Rows | Projection (N × K) | A (ms) | B (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,234 | QKV (21504 × 5376) | 25.198 | 22.979 | −8.81% |
| 3,234 | Attention output (5376 × 7168) | 12.698 | 12.003 | −5.47% |
| 3,234 | FC1 (28672 × 5376) | 33.524 | 30.688 | −8.46% |
| 3,234 | FC2 (5376 × 14336) | 17.368 | 15.677 | −9.74% |
| 3,277 | QKV (21504 × 5376) | 24.909 | 22.900 | −8.06% |
| 3,277 | Attention output (5376 × 7168) | 12.598 | 11.886 | −5.65% |
| 3,277 | FC1 (28672 × 5376) | 33.769 | 30.928 | −8.41% |
| 3,277 | FC2 (5376 × 14336) | 17.870 | 15.988 | −10.53% |
| 3,328 | QKV (21504 × 5376) | 25.225 | 23.147 | −8.24% |
| 3,328 | Attention output (5376 × 7168) | 11.747 | 11.075 | −5.73% |
| 3,328 | FC1 (28672 × 5376) | 33.889 | 31.215 | −7.89% |
| 3,328 | FC2 (5376 × 14336) | 17.651 | 15.872 | −10.08% |

All 599,470,592 BF16 words agreed. All 1,152 sampled CPU checks
passed (maximum absolute error 0.114665). The first two attention
output trials at 3,234 rows exceeded 5% timing spread. Both were
excluded and retained in the raw records. Each timed call includes
streamed reads and a synchronous projection.

### Complete edits

| Tokens | Metric | A retained scales | B serial buffers | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 49.057 | 46.343 | −5.53% | 0.41% / 0.48% |
| 1,186 | DiT (s) | 39.735 | 37.109 | −6.61% | 0.43% / 0.41% |
| 1,186 | Sampled tree peak (GiB) | 7.338 | 6.131 | −16.46% | 0.57% / 0.73% |
| 1,186 | DiT physical peak (GiB) | 7.324 | 6.173 | −15.72% | 0.44% / 0.10% |
| 1,280 | Full edit (s) | 49.568 | 46.658 | −5.87% | 0.29% / 0.82% |
| 1,280 | DiT (s) | 40.288 | 37.383 | −7.21% | 0.19% / 0.93% |
| 1,280 | Sampled tree peak (GiB) | 7.415 | 6.187 | −16.56% | 1.50% / 0.91% |
| 1,280 | DiT physical peak (GiB) | 7.445 | 6.224 | −16.40% | 1.08% / 1.82% |

All six accepted blocks reduced wall time, DiT time and both
physical peaks. The DiT peak reductions exceeded the larger
spread at both endpoints. All 24 timed fills matched the pinned
conditioning, embedding, noise, latent, PNG and table payload
hashes. Both arms used 1,208 MPSGraph Q4 calls per fill.

The two excluded profiles each recorded 1,200 main weight reads.
Main scale reads rose from 200 to 1,200. DiT logical weight bytes
rose from 85,658,962,496 to 91,680,082,496 (+7.03%) per fill.
The [original lifetime checks](contract-serial-reference-fill.md)
still apply. The new range uses the same four blocking projections
after the table save. Weight shapes and scratch capacities stay
fixed as sequence length changes. No borrowed view enters a cache.

At 1,186 tokens the A sample in position two of block two grew swap by
851,968 bytes. The entire block was restarted.
No accepted edit had swap growth or detected native overlap.

Both builds reopened the last timed table at each endpoint with
its checksum intact and retained scales on hits. At 1,229 tokens
and with seed 43, B used the serial buffers. At 1,185 tokens B
kept indexed modulation and reuse. Disabled caching, a blocked save,
1,281 tokens, two images and 4096² retained scales. The performance
fill used NAX with individual submissions. All controls matched
the pinned hashes.

[Raw samples, controls and exclusions](../benchmarks/results/m5-max-36gb-long-serial-fill-v1.json)
