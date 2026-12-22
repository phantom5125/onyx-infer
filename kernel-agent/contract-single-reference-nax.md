# FP32-scale NAX with two submissions for a single H3 reference

2026-12-22 · [#112](https://github.com/phantom5125/onyx-infer/issues/112)
· baseline 7024637 · Apple M5 Max 36 GiB · H3 W4S64

The [previous depth-two measurement](../benchmarks/results/m5-max-36gb-pipelined-reference-v1.json)
recorded 22.849 s in DiT, 27.854 s wall time and a 9.758 GiB sampled
tree peak on a warm 1024² teapot edit. The [two-image experiment](contract-two-reference-nax.md)
used individual submissions. Check the shorter projections and the
dependencies across two command buffers separately.

## Scope and decision

A uses MPSGraph Q4. B uses the staged FP32-scale NAX kernel on
eligible block projections. Limit the change to the existing indexed
performance path with one 32×32 grid, at most 1,185 conditioning
tokens, 1024² output, a modulation hit, prefetch and zero weight cache
budget on this device. Keep depth two, retained scales, dense
attention, RNG, six PDD steps and FP32 VAE. Preserve the Q4S64
pack with zero point 8, FP32 scale per 64 values, BF16-rounded
dequantized weights, BF16 inputs and outputs and FP32 accumulation.
No new buffers, options, formats or changes to unsupported shapes.

Require Release CTest and pytest before timing. Compare two dependent
Q4 and graph submissions with synchronous results at 3,148 and
3,233 rows after draining the queue. Probe all four block-zero
projections with resident weights at both lengths. Require exact
BF16 agreement, real NAX dispatch and a lower median per projection.
Check 96 finite FP64 reference samples per shape with BF16-rounded
weights and absolute error at most `0.05 + 0.005 * abs(expected)`.
Bitwise equality also implies equal relative errors.

Use private caches per build. Exclude first fills and one warmup
per arm. Rotate ABBA, BAAB, ABBA with 12 repetitions of each order
for the probes and one for edits. Compare medians of three block
medians. Exclude overlap or swap growth. Repeat if timing spread
(max/min minus one per arm) exceeds 5%. Retain exclusions. Require
lower wall and DiT times in every block and median savings above
the larger corresponding spread. Allow at most 1% growth in median
sampled tree and DiT lifetime physical peaks. Keep A if inconclusive.

## Reproduction

```bash
.venv/bin/python tools/native_validate.py --suite contract --label single-nax
for rows in 3148 3233; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-exact
  done
done
```

Use the [projection procedure](contract-two-reference-nax.md#reproduction)
and [single-reference edit recipe](contract-pipelined-reference.md#reproduction).
Use the same compiled Metal library for both builds. For warm edits
use seed 42, the teapot request and the gallery teapot reference.
Check indexed modulation, depth two, 1,208 total Q4 calls, prefetch
wait, 59,516,883,008 logical weight bytes and hits in all three
caches. Require identical conditioning, embedding, initial noise,
latent and PNG. Check the [pinned identities](../benchmarks/results/m5-max-36gb-pipelined-reference-v1.json)
and compare against A for the new 1,186-token control (append
` Yes` to the lettering prompt). Include seed 43, lettering with
seed 777, first fills, empty conditioning caches, two references,
low-memory and 4096² controls. Only the warm teapot series measures
full-edit performance.

The paired probe uses deterministic synthetic BF16 activations
and real block-zero H3 weights. Each block repeats the adjacent
`order` 12 times after the initial correctness and warmup calls.
It measures synchronous linear calls including dequantization and
completion. The pipeline CTest separately uses a square synthetic
Q4 layer followed by an MPSGraph addition in each command buffer.
The second consumes the first output. Both outputs are checked
against synchronous MPSGraph after draining the queue.

| Block-zero projection (N × K) | Rows | A (ms) | B (ms) | Change |
| --- | ---: | ---: | ---: | ---: |
| QKV (21504 × 5376) | 3148 | 18.733 | 17.770 | −5.14% |
| Attention output (5376 × 7168) | 3148 | 6.104 | 5.776 | −5.37% |
| FC1 (28672 × 5376) | 3148 | 25.059 | 23.675 | −5.52% |
| FC2 (5376 × 14336) | 3148 | 13.295 | 10.814 | −18.66% |
| QKV (21504 × 5376) | 3233 | 19.405 | 18.198 | −6.22% |
| Attention output (5376 × 7168) | 3233 | 6.243 | 5.963 | −4.48% |
| FC1 (28672 × 5376) | 3233 | 25.767 | 24.248 | −5.90% |
| FC2 (5376 × 14336) | 3233 | 13.272 | 11.081 | −16.51% |

All 388,781,568 BF16 outputs matched. The largest sampled absolute
error was 0.114665 for FC2. All 768 CPU samples passed their
value-dependent tolerances. Maximum probe spread was 2.62% or less.
The probe excludes streaming and graph overlap. The full edit
determines the benefit with two submissions in flight.

## Episode 1 · 2026-12-22

| Median | A MPSGraph | B NAX with fallback | Change | Spread A / B |
| --- | ---: | ---: | ---: | ---: |
| Wall (s) | 27.705 | 24.086 | −13.06% | 0.43% / 0.32% |
| DiT (s) | 22.767 | 19.123 | −16.01% | 0.08% / 0.07% |
| Sampled tree peak (GiB) | 9.788 | 6.241 | −36.24% | 0.18% / 0.26% |
| DiT physical peak (GiB) | 9.763 | 6.231 | −36.18% | 0.12% / 1.00% |
| Prefetch wait (ms) | 95.403 | 47.474 | −50.24% | 8.50% / 15.98% |

All three blocks improved wall time, DiT and both physical peaks.
Prefetch wait includes queue drain and varied by more than 5%.
Treat this counter as diagnostic. Both builds retained depth two,
indexed modulation and 59,516,883,008 logical weight bytes. A made
1,208 MPSGraph Q4 calls. B made 1,200 FP32-scale NAX and eight
MPSGraph Q4 calls. All 12 timed edits matched the pinned hashes
without swap growth or detected overlap. No timing blocks were
excluded. Wall time includes child launch and tensor checksums.
Tree sampling can miss brief peaks. The DiT peak covers the
lifetime of the stage process.

The [raw measurements](../benchmarks/results/m5-max-36gb-single-reference-nax-v1.json)
link edits to hashes via `identity`. All controls passed.

- Lettering with 1,185 tokens, seed 43 and fresh vision and VAE
  caches each used 1,200 NAX calls in B. The first seed-43 control
  matched the pinned hashes but showed 66,781,184 bytes of swap
  growth. It is retained in `excluded_controls`. Its repeat was clean.
- At 1,186 tokens both builds produced identical outputs with
  gathered modulation, MPSGraph Q4 and depth zero. The 4096²
  control also used that path and matched pinned hashes. The
  low-memory control retained serial indexed modulation and MPSGraph Q4.
- Both two-image orders kept 1,200 NAX calls with depth zero and
  matched their respective pinned hashes. First fills with one
  reference used MPSGraph Q4 at depth two and gathered modulation.
  Their DiT peaks were 10.289 and 11.630 GiB. These individual
  observations do not establish a difference between builds.
- Both builds passed 37 Release CTests and 162 Python tests.

Promote B only within the stated limits. The speed and memory
comparison covers the warm seed-42 teapot request with one gallery
teapot reference. The results do not predict first-fill memory.
