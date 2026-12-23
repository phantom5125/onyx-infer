# FP32-scale NAX on a two-reference modulation cache fill

2026-12-23 · [#116](https://github.com/phantom5125/onyx-infer/issues/116)
· baseline 559686f (same tree as 6165c25) · Apple M5 Max 36 GiB · H3 W4S64

The [previous two-image control](../benchmarks/results/m5-max-36gb-single-reference-fill-nax-v1.json)
spent 52.423 s in DiT out of 60.504 s with 1,208 MPSGraph Q4
calls, gathered modulation and depth zero. Only the first image
had warm conditioning. Compare repeated modulation fills with warm
conditioning for both images and both builds.

## Scope and decision

A keeps MPSGraph Q4. B enables the existing FP32-scale NAX block
projections after a successful modulation save (`miss`) for two
32×32 grids with up to 2,216 conditioning tokens. Require 1024²
output, performance priority, MPSGraph linear backend, prefetch,
zero weight cache budget and exactly 36 GiB on M5 Max. Keep gathered
modulation on fills, individual submissions, retained scales, dense
attention, RNG, six PDD evaluations and FP32 VAE. Preserve Q4S64
zero point 8, FP32 scales, BF16-rounded weights, BF16 inputs and
outputs and FP32 accumulation. No new buffers, cache keys, formats
or options. Keep other requests on their existing paths.

Require Release CTest and pytest before timing. Check every BF16
word on the four block-zero projections at 5,203 and 5,288 rows.
Require actual NAX dispatch and lower median time at each shape.
Check 96 FP64 dot products per shape using BF16-rounded weights.
Require finite results and absolute error at most
`0.05 + 0.005 * abs(expected)`. Bitwise agreement also gives equal
relative errors.

Check pinned conditioning, embedding, noise, latent and PNG
[hashes](../benchmarks/results/m5-max-36gb-two-reference-nax-v1.json),
table payload and file identity within each build. Require 1,208 Q4
calls and 85,658,962,496 logical weight bytes on fills. Reopen saved
entries in both arms. Include reversed order, seed 43, lettering,
2,217 tokens, one image, low-memory, disabled cache, failed save
and 4096² controls.

Rotate ABBA, BAAB, ABBA with 12 repetitions of each order for the
probe and one for edits. Use medians of three block medians. Exclude
swap growth and native overlap. Repeat on timing spread over 5%
(max/min minus one for either arm on operator, DiT or wall time).
Keep exclusions. Require lower DiT and wall time in all three blocks
with median gains above the larger corresponding spread and at most
1% growth in median sampled tree and DiT lifetime physical peaks.
Keep A on inconclusive results.

## Reproduction

```bash
.venv/bin/python tools/native_validate.py --suite contract --label pair-fill-nax
for rows in 5203 5288; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-exact
  done
done
```

Combine the [two-reference request](contract-two-reference.md#reproduction)
and [first-fill procedure](contract-single-reference-fill-nax.md#reproduction).
Use the 1024² seed-42 teapot request with the Moka pot first and
the teapot second. Prime private conditioning caches per arm with
one edit and run one excluded warmup with those caches. Use a new
empty modulation directory per fill, including preparation and
warmup. Keep the same compiled Metal library. Verify both vision
and VAE hits on the timed series and check the saved table digest.
Reopen the final timed directory per arm for the hit controls.
Wall time includes child launch, tensor checksums and child exit.

## Operator comparison

Each synchronous probe uses resident block-zero weights and
deterministic synthetic BF16 inputs. For each block, read the
48 samples in the indicated order repeated 12 times. With one
correctness call and four warmups per arm, each probe made 77 NAX
calls. The timings exclude weight streaming and table construction.

| Projection (N × K) | Rows | A (ms) | B (ms) | Change |
| --- | ---: | ---: | ---: | ---: |
| QKV (21504 × 5376) | 5203 | 31.763 | 29.737 | −6.38% |
| Attention output (5376 × 7168) | 5203 | 10.515 | 9.560 | −9.08% |
| FC1 (28672 × 5376) | 5203 | 42.369 | 40.072 | −5.42% |
| FC2 (5376 × 14336) | 5203 | 19.910 | 17.679 | −11.21% |
| QKV (21504 × 5376) | 5288 | 32.166 | 30.196 | −6.12% |
| Attention output (5376 × 7168) | 5288 | 10.620 | 9.714 | −8.53% |
| FC1 (28672 × 5376) | 5288 | 43.123 | 40.402 | −6.31% |
| FC2 (5376 × 14336) | 5288 | 20.066 | 17.934 | −10.63% |

All 639,195,648 output words matched. All 768 sampled CPU checks
passed the value-dependent tolerance. The largest absolute error
was 0.10160634 for FC2. Maximum timing spread was below 0.84%.

## Episode 1 · 2026-12-23

| Metric | A MPSGraph | B NAX with fallback | Change | Spread A / B |
| --- | ---: | ---: | ---: | ---: |
| Full edit (s) | 60.117 | 56.537 | −5.96% | 0.29% / 0.76% |
| DiT (s) | 53.707 | 50.142 | −6.64% | 0.25% / 0.75% |
| Sampled process-tree peak (GiB) | 8.208 | 6.112 | −25.54% | 0.77% / 0.56% |
| DiT physical peak (GiB) | 8.308 | 6.089 | −26.72% | 1.67% / 0.71% |
| Prefetch wait (ms) | 3182.475 | 3171.486 | −0.35% | 1.06% / 1.01% |

B improved time and physical peaks in all three blocks. The
prefetch wait counter includes queue drain and its change was
within spread. The tree sampler can miss short peaks. The DiT
peak covers that stage's process lifetime.

All 12 timed edits used 2,131 conditioning tokens, gathered
modulation and individual submissions. Each read 85,658,962,496
logical weight bytes. A made 1,208 MPSGraph Q4 calls. B made
1,200 FP32-scale NAX and eight MPSGraph Q4 calls. The modulation
payload and pinned tensor and PNG hashes matched throughout.

In the [raw data](../benchmarks/results/m5-max-36gb-two-reference-fill-nax-v1.json),
`identity` links each run to its hashes and `cache_id` identifies
the private modulation directory. Both builds reopened the last
timed entry without changing its file checksum. These hits used
indexed modulation, 1,200 NAX calls and 59,516,883,008 logical
weight bytes. No native overlap was detected.

An A warmup and the first A sample of block one saw 5,701,632 and
327,680 bytes of swap growth respectively. Both were excluded and
repeated.

- Both builds passed the 2,216-token lettering comparison. B used
  NAX there, with seed 43 and with the references reversed. Reversing
  the order changed patches and latent exactly as in the pinned run.
- At 2,217 tokens, on low-memory and at 4096² the pair stayed on
  MPSGraph Q4. A single teapot reference retained NAX and depth two.
- Disabling caching preserved lazy modulation. Using a regular file
  as the cache directory returned `write_failed` and left the file
  untouched. Both cases used MPSGraph Q4. CTest also checks
  `unavailable`, grid geometry and a third reference.
- All control hashes matched. Both builds passed 37 Release CTests
  and 162 Python tests.

Promote B for successful two-reference fills within the stated
bounds. The timing result covers this seed-42 teapot edit with
warm conditioning. The initial edits that populated the vision
and VAE caches are excluded from this comparison.
