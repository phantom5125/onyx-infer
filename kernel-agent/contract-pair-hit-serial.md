# Serial projection buffers on two-reference modulation cache hits

2027-01-02 UTC · [#196](https://github.com/phantom5125/onyx-infer/issues/196)
· 404c8cf · Apple M5 Max 36 GiB · H3 W4S64

The two [cache-hit controls in #194](../benchmarks/results/m5-max-36gb-pair-off-index-v1.json)
took 65.235 and 65.019 s at 2,131 combined tokens. DiT took
53.340 and 53.182 s and peaked at 8.159 and 8.125 GiB. Both
retained main scales and gathered modulation. Hits skip table
projections. Test serial reuse separately on actual cache hits.

## Scope and decision

Compare A (fresh projection buffers and retained main scales)
with B (reuse the existing serial Q4 weight and FP32 scale buffers).
Change only low-memory 1024² modulation cache hits on M5 Max
36 GiB with two 32×32 grids, up to 2,216 combined text and
vision tokens, individual blocking MPSGraph projections, no
prefetch and zero weight cache budget. Preserve gathered BF16
modulation on hits, the 4,096 MiB MLX free-buffer limit during
preparation, bypassed conditioning caches, dense attention, six
PDD evaluations, RNG and FP32 VAE. Keep saves, disabled caching
with indexing, cache failures, other shapes and performance mode
unchanged. No kernel, packing, cache format or buffer size changes.

Require Release CTest and pytest on both builds. Check real
block-zero QKV, output, FC1 and FC2 at 5,203 and 5,288 rows,
including streamed reads. Require exact BF16 equality and 96
finite FP64 checks per shape within `0.05 + 0.005 * abs(expected)`
using offset-8 W4S64 with FP32 scales and BF16-rounded weights.
Verify logical bytes. Operator timing is diagnostic.

Require a successful private save per build followed by verified
hits with unchanged file checksum, inode, size and modification
time. Pin table payload, tokens, conditioning, embedding, noise,
latent and PNG hashes. Require 1,208 MPSGraph Q4 calls per hit,
59,516,883,008 vs 65,538,003,008 logical DiT weight bytes and
200 vs 1,200 main scale reads in separate profiles. Cover reversed
image order, seed 43, 2,217 tokens, successful saves, disabled
caching, blocked writes, one and three references, text-only,
4096² and performance priority.

After matched warmups rotate ABBA, BAAB, ABBA with 12 repetitions
per operator block and one per edit block. Compare medians of
three block medians. Retain and repeat swap growth, overlapping
native work, model service activity of at least 0.1 CPU seconds
per request (0.15 at 4096²) or within-arm spread above 5% for
operator, full or DiT time (max/min minus one).

At each length require lower sampled process-tree and DiT physical
peaks in all three blocks with median savings above both corresponding
spreads. Allow at most 1% growth in median full and DiT times per
length. Keep retained scales on uncertainty.

## Reproduction

Use separate Release binaries and the same Metal library.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label pairhitserial-local
for rows in 5203 5288; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-serial
  done
done
```

Use the [#194 requests](../benchmarks/results/m5-max-36gb-pair-off-index-v1.json)
and [#180 hit procedure](contract-long-read-serial.md#reproduction).
Prime a private directory for each binary with the teapot prompt,
teapot then Moka pot and seed 42. Reopen that table for the same
request (2,131 tokens) and the lettering prompt with Moka pot then
teapot and seed 777 (2,216 tokens). The reference sampling schedule
is the same. Append ` Yes` to the lettering prompt for 2,217 tokens.
Time a fresh unprofiled process per edit including launch, tensor
hashing and exit. Verify cache files outside the timing interval.
Set `ONYX_DIT_WEIGHT_PROFILE=1` only on a separate 2,131-token
hit per build.

## Episode 1 · 2027-01-02 UTC · PROMOTED

The sampled process-tree peak fell 1.22–1.23 GiB and the DiT
physical peak fell 1.18–1.36 GiB. Full wall time fell 2.56–2.62 s
(3.90–4.04%) and DiT time fell 4.86–4.90%. All four metrics
improved in every block, with median gains above the corresponding
spreads of both builds. Preparation used the same code and took
0.02–0.07 s longer on B. The sampled tree can miss brief peaks
and read below the DiT lifetime peak.

All 24 timed hits matched pinned tokens, conditioning, embedding,
noise, latent, PNG and table payload hashes. Each ran 1,208
MPSGraph Q4 calls. Logical DiT weight reads rose from 59,516,883,008
to 65,538,003,008 bytes. The five later passes reread 6,021,120,000
scale bytes in total. Physical storage traffic and latency depend
on the OS file cache. These timings cover two requests on one
machine.

| Tokens | Metric | A retained scales | B serial buffers | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,131 | Full edit (s) | 64.770 | 62.151 | −4.04% | 0.21% / 0.30% |
| 2,131 | DiT (s) | 52.980 | 50.382 | −4.90% | 0.41% / 0.32% |
| 2,131 | Preparation (s) | 3.765 | 3.783 | +0.48% | 1.19% / 0.55% |
| 2,131 | Sampled tree peak (GiB) | 8.087 | 6.865 | −15.11% | 0.42% / 0.05% |
| 2,131 | DiT physical peak (GiB) | 8.099 | 6.921 | −14.54% | 1.08% / 0.44% |
| 2,216 | Full edit (s) | 65.566 | 63.006 | −3.90% | 0.10% / 0.13% |
| 2,216 | DiT (s) | 53.674 | 51.068 | −4.86% | 0.08% / 0.32% |
| 2,216 | Preparation (s) | 3.729 | 3.798 | +1.86% | 0.78% / 0.83% |
| 2,216 | Sampled tree peak (GiB) | 8.137 | 6.909 | −15.10% | 0.23% / 0.23% |
| 2,216 | DiT physical peak (GiB) | 8.258 | 6.900 | −16.44% | 2.29% / 1.92% |

Separate 2,131-token profiles counted 1,200 main weight reads
(57,802,752,000 bytes) on each build. Main scale reads increased
from 200 to 1,200 (1,204,224,000 to 7,225,344,000 bytes). These
profile runs were excluded from timing.

All eight block-zero projection comparisons matched bitwise in
BF16. All 768 FP64 samples passed the stated mixed tolerance.
The maximum absolute error was 0.101606343. Operator timings
include streamed reads.

| Rows | Block-zero projection | A (ms) | B (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 5,203 | `attn.qkv_proj` | 37.590 | 34.928 | −7.08% |
| 5,203 | `attn.out_proj` | 14.154 | 13.327 | −5.84% |
| 5,203 | `mlp.fc1` | 49.082 | 45.503 | −7.29% |
| 5,203 | `mlp.fc2` | 23.642 | 21.907 | −7.34% |
| 5,288 | `attn.qkv_proj` | 37.916 | 35.248 | −7.04% |
| 5,288 | `attn.out_proj` | 15.124 | 14.328 | −5.26% |
| 5,288 | `mlp.fc1` | 50.302 | 46.250 | −8.05% |
| 5,288 | `mlp.fc2` | 23.839 | 22.070 | −7.42% |

The 26 supplemental edits include private saves at both lengths,
reopening the second file, reversed order, seed 43, 2,217 tokens,
disabled caching at both lengths, blocked writes and separate
profiles on both builds. Candidate-only checks covered hits with
one and three references, text-only generation with caching off,
a 4096² hit and performance saves and hits. All matched the pinned
outputs. Reversing the images produced the expected distinct
hashes. Both performance references missed then hit their private
vision and VAE caches.

Cache keys include the binary digest. Each file retained its
checksum, inode, size and modification time across hits. The BF16
payload matched across builds. The 2,217-token hits kept
59,516,883,008 logical bytes. Successful saves and blocked writes
kept 85,658,962,496 bytes, and disabled caching kept indexed
modulation with 91,680,082,496 bytes. Unit tests cover unavailable
caches, equal-area grids with different dimensions and the token
boundary.

All operator probes, warmups and timed blocks passed on the
first attempt. Swap growth caused the following control repeats.

- A `save` (1 excluded)
- B `text` (1 excluded)

The raw data retains all exclusions. No accepted run had swap
growth or detected native overlap.

Both Release builds passed 52 CTest cases and 165 pytest tests.

[Raw measurements](../benchmarks/results/m5-max-36gb-pair-hit-serial-v1.json)
