# Serial projection buffers for two references with modulation caching disabled

2027-01-01 UTC · [#192](https://github.com/phantom5125/onyx-infer/issues/192)
· f5a678a · Apple M5 Max 36 GiB · H3 W4S64

After [#190](../benchmarks/results/m5-max-36gb-pair-preparation-v1.json),
the 2,131-token edit took 67.584 s, including 55.849 s in DiT.
DiT peaked at 8.130 GiB and the sampled process tree at 8.144 GiB.
Test whether streaming main scales on all six passes can reduce both
peaks while retaining the same BF16 modulation and preparation paths.

## Scope and decision

Compare A (fresh projection buffers and retained main scales) with B
(reuse the existing serial Q4 weight and FP32 scale buffers). Only
change low-memory 1024² edits on M5 Max 36 GiB with two 32×32 grids,
at most 2,216 combined text and vision tokens, explicit
`--no-modulation-cache`, individual blocking MPSGraph submissions,
no prefetch and zero weight cache budget. Keep the 4,096 MiB MLX
cache limit for preparation, bypassed conditioning caches, eager
modulation tables, gathered BF16 rows, dense attention, six PDD
evaluations, RNG and FP32 VAE. Preserve hits, saves, failures,
performance priority and other shapes. No kernel, flag or pack changes.

Require Release CTest and pytest on both builds before timing. Check
real block-zero QKV, output, FC1 and FC2 at 5,203 and 5,288 rows
including streamed reads. Require bitwise BF16 equality and 96 finite
FP64 checks per shape within `0.05 + 0.005 * abs(expected)` with
offset-8 W4S64 and BF16-rounded weights. Check logical bytes.
Operator timing is diagnostic.

Require disabled status without modulation file access or creation,
1,208 MPSGraph Q4 calls and 85,658,962,496 vs 91,680,082,496 logical
DiT weight bytes. Profile the 200 vs 1,200 main scale reads separately.
Pin conditioning, order, embedding, noise, latent and PNG hashes.
Cover reversed order, seed 43, 2,217 tokens, one and three references,
text-only, successful saves, hits, blocked writes, performance and 4096².

After matched warmups rotate ABBA, BAAB, ABBA with 12 repetitions
per operator block and one per edit block. Compare medians of the
three block medians. Retain and repeat swap growth, overlapping
native work, model service activity of at least 0.1 CPU seconds
per request (0.15 at 4096²) or within-arm timing spread above 5%
for operator, full or DiT time (max/min minus one).

At each length require lower sampled process-tree and DiT physical
peaks in all three blocks, with median savings above both within-arm
spreads for each metric. Allow at most 1% growth in median full and
DiT time per length. Keep retained scales on uncertainty.

## Reproduction

Use separate Release binaries and the same Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label pairoffserial-local
for rows in 5203 5288; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-serial
  done
done
```

Use the [#190 requests](../benchmarks/results/m5-max-36gb-pair-preparation-v1.json)
and [disabled-cache procedure](contract-serial-disabled-reference.md#reproduction).
Run the teapot prompt, teapot then Moka pot, seed 42 (2,131 tokens),
and the lettering prompt, Moka pot then teapot, seed 777 (2,216 tokens).
Use a fresh unprofiled process per edit including launch, tensor
hashing and exit. Append ` Yes` to the lettering prompt for 2,217 tokens.
Set `ONYX_DIT_WEIGHT_PROFILE=1` only for a separate 2,131-token
request per build.

## Episode 1 · 2027-01-02 UTC · PROMOTED

The sampled process-tree peak fell 1.21–1.22 GiB and DiT physical
peak fell 1.20–1.25 GiB. Full wall time fell 2.62–2.67 s and DiT
time fell 4.34–4.58%. Both peaks and both times improved in every
block. Each median reduction exceeded both corresponding spreads.
Preparation used the same code in both builds. Independent peak
sampling can miss short spikes, so the tree estimate can be
slightly below the DiT value.

All 24 timed edits matched pinned tokens, conditioning, embedding,
noise, latent and PNG hashes. Each ran 1,208 MPSGraph Q4 calls.
DiT logical weight reads rose from 85,658,962,496 to 91,680,082,496
bytes. Rereading scales on five later passes adds 6,021,120,000
logical bytes per edit. Physical storage traffic and latency
depend on the OS file cache. These results cover two requests
on one machine.

| Tokens | Metric | A retained scales | B serial buffers | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,131 | Full edit (s) | 69.537 | 66.863 | −3.85% | 0.46% / 0.13% |
| 2,131 | DiT (s) | 57.476 | 54.979 | −4.34% | 0.08% / 0.33% |
| 2,131 | Preparation (s) | 3.909 | 3.843 | −1.68% | 1.66% / 1.21% |
| 2,131 | Sampled tree peak (GiB) | 8.153 | 6.939 | −14.88% | 0.56% / 0.56% |
| 2,131 | DiT physical peak (GiB) | 8.121 | 6.917 | −14.82% | 1.30% / 0.94% |
| 2,216 | Full edit (s) | 70.414 | 67.789 | −3.73% | 1.46% / 0.94% |
| 2,216 | DiT (s) | 58.470 | 55.793 | −4.58% | 1.58% / 1.02% |
| 2,216 | Preparation (s) | 3.920 | 3.856 | −1.62% | 2.60% / 1.89% |
| 2,216 | Sampled tree peak (GiB) | 8.204 | 6.988 | −14.83% | 0.55% / 0.74% |
| 2,216 | DiT physical peak (GiB) | 8.208 | 6.957 | −15.25% | 1.73% / 0.89% |

Separate 2,131-token profiles counted 1,200 main weight reads
(57,802,752,000 bytes) on each build. Main scale reads increased
from 200 to 1,200 (1,204,224,000 to 7,225,344,000 bytes). Profile
times are excluded from the comparison.

All eight real block-zero projection comparisons matched bitwise
in BF16. All 768 FP64 samples passed the stated mixed tolerance.
The largest absolute error was 0.101606343. Timings include weight reads.

| Rows | Block-zero projection | A (ms) | B (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 5,203 | `attn.qkv_proj` | 37.575 | 34.865 | −7.21% |
| 5,203 | `attn.out_proj` | 15.349 | 14.543 | −5.25% |
| 5,203 | `mlp.fc1` | 49.247 | 45.869 | −6.86% |
| 5,203 | `mlp.fc2` | 24.066 | 22.303 | −7.33% |
| 5,288 | `attn.qkv_proj` | 37.372 | 34.906 | −6.60% |
| 5,288 | `attn.out_proj` | 15.232 | 14.384 | −5.57% |
| 5,288 | `mlp.fc1` | 49.969 | 46.496 | −6.95% |
| 5,288 | `mlp.fc2` | 24.173 | 22.485 | −6.98% |

Twenty supplemental edits checked both builds on reversed order,
seed 43, the 2,217-token boundary, cache saves, reopens, blocked
writes and separate weight profiles. Candidate-only checks covered
one and three references, text-only, 4096² and performance saves
and hits. All matched pinned outputs. Reversing the images changed
the output as expected. The 2,217-token edit and blocked write kept
85,658,962,496 logical bytes on both builds. Reopened tables retained
their checksums, inodes, sizes and modification times. Blocked paths
remained intact. The two performance references missed then hit
their private vision and VAE caches. Unit tests cover unavailable
caches, equal-area grids with different dimensions and the token
boundary.

Swap growth caused one A warmup and four block attempts to be
repeated. At 2,131 tokens these attempts stopped after ABBA in
block one and BA in block two. At 2,216 tokens they stopped after
BAAB in block two and A in block three. Two 4096² controls on B also required repeats for swap growth. The raw data retains all exclusions. No accepted run had swap
growth or detected native overlap.

Both Release builds passed 52 CTest cases and 165 pytest tests.

[Raw measurements](../benchmarks/results/m5-max-36gb-pair-off-serial-v1.json)
