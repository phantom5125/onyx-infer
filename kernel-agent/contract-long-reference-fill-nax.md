# Single-reference NAX fills above the pipeline limit

2026-12-23 · [#122](https://github.com/phantom5125/onyx-infer/issues/122)
· baseline 1aea293 · Apple M5 Max 36 GiB · H3 W4S64

The [previous lettering controls](../benchmarks/results/m5-max-36gb-single-reference-fill-indexed-v1.json)
took 28.528 s at 1,185 tokens and 39.290 s at 1,186. The latter
spent 34.135 s in DiT with 1,208 MPSGraph Q4 calls. Those controls
changed prompt, build and graph depth. Compare A (MPSGraph) and B
(existing FP32-scale NAX for eligible projections) on identical
prompts with individual submissions and gathered modulation.

## Scope and decision

Only change successful modulation saves for one 32×32 reference
and 1,186 through 1,280 combined text and vision tokens. Require
performance priority, M5 Max 36 GiB, 1024² output, MPSGraph linears,
prefetch and a zero weight cache budget. Preserve graph depth zero,
retained scales, dense attention, six PDD evaluations, RNG, FP32 VAE,
cache identity rules and weight format. No new runtime buffers.
Keep hits and the existing depth-two and low-memory selectors intact.

Require Release CTest and pytest on both builds. Check block-zero
QKV, attention output, FC1 and FC2 at 3,234, 3,277 and 3,328 rows.
Require real NAX dispatch, lower medians and identical BF16 words
at every shape. Check 96 FP64 dot products per shape with W4S64
zero point 8, original FP32 scales and BF16-rounded weights. Require
finite error at most `0.05 + 0.005 * abs(expected)`.

Time both endpoints separately. Use seed 777 with one gallery
teapot reference and the lettering prompt. Add one " Yes" token
at 1,186. Use longer drawing instructions at 1,229 and 1,280.
Check conditioning, embedding, noise, latent, PNG and table payload
against the pinned 1,186-token control and fresh A results for new
requests. Expect 1,208 Q4 calls and 85,658,962,496 logical weight
bytes per fill. Check reopened entries, changed seed, 1,185 and
1,281 tokens, low-memory, disabled caching, failed writes, two
references and 4096².

Rotate ABBA, BAAB, ABBA with 12 repetitions per order for each probe
and one for each timed edit series. Compare medians of the three
block medians. Exclude swap growth and overlap. Repeat on operator,
wall or DiT timing spread over 5% (max/min minus one per arm).
Retain exclusions. At each endpoint require lower wall and DiT time
in every block, median gains above the larger corresponding spread
and at most 1% growth in median sampled tree and DiT lifetime peaks.
Keep A on uncertainty.

## Reproduction

Build both revisions separately in Release mode with the same
compiled Metal library. Run the paired probes from B.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label long-fill-nax
for rows in 3234 3277 3328; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-exact
  done
done
```

Follow the [single-reference fill procedure](contract-single-reference-fill-nax.md#reproduction).
Prime private vision and VAE directories per arm. Use a fresh
process and empty modulation directory for every fill. Exclude
one warmup per arm per endpoint. Verify both conditioning hits on
the timed edits. Reopen the last timed directory per arm at each
endpoint and compare the complete file checksum within that build.
Wall time includes launch, tensor checksums and child exit.

## Operator comparison

Use the exact prompts in `prompts` in the [raw data](../benchmarks/results/m5-max-36gb-long-reference-fill-nax-v1.json).
The single reference contributes 1,031 conditioning tokens. The
remaining 155, 198 or 249 prompt tokens bring the sequence to
3,234, 3,277 or 3,328 rows after adding the reference and target
patches. Each probe used resident block-zero weights and synthetic
BF16 inputs. Every timing array follows its adjacent order repeated
12 times. Including verification and warmups each probe made 77 NAX
calls. The timings exclude weight streaming and table preparation.

| Rows | Projection (N × K) | A (ms) | B (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,234 | QKV (21504 × 5376) | 19.064 | 17.938 | −5.91% |
| 3,234 | Attention output (5376 × 7168) | 6.249 | 5.816 | −6.93% |
| 3,234 | FC1 (28672 × 5376) | 25.272 | 23.703 | −6.21% |
| 3,234 | FC2 (5376 × 14336) | 13.270 | 10.954 | −17.46% |
| 3,277 | QKV (21504 × 5376) | 19.115 | 18.093 | −5.35% |
| 3,277 | Attention output (5376 × 7168) | 6.357 | 5.944 | −6.49% |
| 3,277 | FC1 (28672 × 5376) | 25.425 | 24.017 | −5.54% |
| 3,277 | FC2 (5376 × 14336) | 13.679 | 11.149 | −18.49% |
| 3,328 | QKV (21504 × 5376) | 19.458 | 18.258 | −6.16% |
| 3,328 | Attention output (5376 × 7168) | 6.382 | 5.963 | −6.56% |
| 3,328 | FC1 (28672 × 5376) | 25.745 | 24.246 | −5.82% |
| 3,328 | FC2 (5376 × 14336) | 13.519 | 11.164 | −17.42% |

All 599,470,592 BF16 results matched. All 1,152 CPU checks passed
the value-dependent tolerance. The largest sampled absolute error
was 0.11466449 on FC2. Maximum operator spread was below 2.01%.

## Episode 1 · 2026-12-23

| Tokens | Metric | A MPSGraph | B NAX with fallback | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 39.553 | 37.315 | −5.66% | 0.79% / 0.20% |
| 1,186 | DiT (s) | 34.472 | 32.305 | −6.29% | 1.08% / 0.27% |
| 1,186 | Sampled tree peak (GiB) | 7.434 | 5.236 | −29.57% | 0.36% / 1.96% |
| 1,186 | DiT physical peak (GiB) | 7.416 | 5.241 | −29.34% | 0.27% / 3.01% |
| 1,186 | Prefetch wait (ms) | 3150.387 | 3149.063 | −0.04% | 0.82% / 0.48% |
| 1,280 | Full edit (s) | 40.394 | 38.191 | −5.45% | 0.76% / 0.29% |
| 1,280 | DiT (s) | 35.242 | 33.014 | −6.32% | 0.44% / 0.26% |
| 1,280 | Sampled tree peak (GiB) | 7.468 | 5.292 | −29.13% | 0.20% / 0.10% |
| 1,280 | DiT physical peak (GiB) | 7.453 | 5.280 | −29.15% | 1.18% / 0.54% |
| 1,280 | Prefetch wait (ms) | 3125.169 | 3140.009 | +0.47% | 0.40% / 1.46% |

All six blocks improved time and physical peaks. The sampled
process-tree peak may miss brief allocations. DiT peak covers
that stage's process lifetime. Prefetch wait includes queue drain.
The wait differences fell within spread.

Every timed fill used gathered modulation at depth zero and read
85,658,962,496 logical weight bytes. A used 1,208 MPSGraph Q4 calls.
B used 1,200 FP32-scale NAX and eight MPSGraph Q4 calls. Across 24
timed edits no swap growth or native overlap was detected. The
`service_cpu_s` field records CPU time for a local MLX service.
A change of 0.1 s or more would exclude the sample.

At 1,186 tokens the first A preparation and the first A sample of
block one saw 7,405,568 and 327,680 bytes of swap growth. At 1,280
tokens the first attempts at blocks one and three saw 327,680 and
315,490,304 bytes of growth. The preparation and affected blocks
were repeated in full. The 1,185-token check and initial 4096²
baseline each saw 327,680 bytes of swap growth. The 4096²
comparison also initially selected an old seed-42, 1,100-token
reference. The corrected check compares fresh A and B results at
seed 777 and 1,186 tokens. The original output matches the rerun.

Each `identity` links the measurement to its hashes. A and B
matched at both endpoints for conditioning, embedding, noise,
latent and PNG. The 1,186-token case also matched the prior
control. All timed entries shared the same table payload. Reopening
the last `cache_id` for each build at each length preserved file
checksums and selected gathered modulation, depth zero and 1,208
MPSGraph Q4 calls with 59,516,883,008 logical bytes.

- B used NAX at 1,229 tokens and on seed 43 at 1,186 tokens.
  Both matched A. At 1,185 tokens a fill retained NAX at depth two.
  At 1,281 tokens both builds used MPSGraph Q4 at depth zero.
- Disabled caching and a blocked directory preserved MPSGraph Q4
  and depth zero. The former used lazy modulation. The latter
  returned `write_failed` and left the regular file intact.
- Low-memory and 4096² kept MPSGraph Q4. The two-image teapot then
  Moka pot control kept indexed modulation and NAX. All hashes
  matched stock or pinned controls. Both builds passed 38 Release
  CTests and 162 Python tests.

Promote B for successful saves in the tested range. The measured
speedups cover the two endpoint prompts with warm conditioning.
No timing claim applies to hits, cold conditioning, intermediate
lengths or fallback cases.
