# FP32-scale NAX projections for two H3 references

2026-12-22 · [#110](https://github.com/phantom5125/onyx-infer/issues/110)
· baseline 192aff8 · Apple M5 Max 36 GiB · H3 W4S64

The [previous stock arm](../benchmarks/results/m5-max-36gb-two-reference-resnorm-v1.json)
spent 47.028 s in DiT out of 53.371 s wall time with 1,208 MPSGraph
Q4 calls at 5,203 rows. The [earlier 1,093-row comparison](contract-m5-max-q4-critical-path.md)
measured QKV at 8.637 ms on MPSGraph and 6.096 ms on staged NAX.
Check how those paths scale with two references.

## Scope and gates

Compare A (MPSGraph) to B (existing staged NAX with FP32 scales)
for the four block projections at 5,203 and 5,288 rows. Preserve
Q4S64 weights, zero point 8, FP32 scale per 64 values, one BF16
rounding of each dequantized weight, BF16 activations, FP32
accumulation and BF16 output. No new inference buffers, formats or
options. Retain alignment, shape, bias, dtype and device fallbacks.

Limit B to existing indexed performance edits with a modulation
cache hit, two 32×32 grids, 1024² output and at most 2,216 text
and vision tokens on M5 Max 36 GiB. Keep individual graph submissions,
prefetch, zero weight cache budget, retained scales, attention, RNG,
six PDD evaluations and FP32 VAE fixed. A faster projection may
expose prefetch waits. Measure both full latency and physical peaks.

Require Release CTest and pytest before timing. Compare all BF16
words with A. Check 96 sampled FP64 dot products per projection
using BF16-rounded weights. Require finite results and absolute
error at most `0.05 + 0.005 * abs(expected)`. Bitwise agreement
also requires the same relative errors. Confirm actual dispatch.
Require lower median for every enabled projection at both lengths.
If a shape loses, keep it on A and evaluate a narrower policy
separately. Reject any output mismatch.

Use three ABBA, BAAB, ABBA blocks with 12 repetitions of the order
per block for operators and one per block for edits. Compare medians
of the three block medians. Exclude overlap and swap growth. Repeat
on timing spread above 5% (max/min minus one per arm). Retain
exclusions. Require lower DiT and wall time in all three blocks,
median savings beyond the larger corresponding spread and at most
1% growth in median sampled process-tree and DiT lifetime physical
peaks. Keep A on inconclusive results.

## Reproduction

```bash
.venv/bin/python tools/native_validate.py --suite contract --label pair-nax
for rows in 5203 5288; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-exact
  done
done
```

Use the [two-reference replay procedure](contract-two-reference.md#reproduction)
with the same compiled Metal library for both builds. Fill private
caches and exclude one warmup per arm. Use the seed-42 teapot
request, Moka pot then teapot, with warm vision, VAE and modulation
caches. Check depth zero, 1,208 total Q4 dispatches and 59,516,883,008
logical weight bytes on timed edits. Require pinned conditioning,
embedding, noise, latent and PNG hashes from the [prior study](../benchmarks/results/m5-max-36gb-two-reference-v1.json).
Include first fills, seed 43, reversed references, lettering,
2,217 tokens, one reference, low-memory and 4096² fallback before
shipping. Controls are correctness checks only.

The paired probe uses block-zero weights and deterministic normal
BF16 activations (seed 11). Each projection stays resident during
the isolated test. One correctness call on each path precedes four
warmups per arm. Each timed call covers synchronous
`GraphSession::linear`, including dequantization, output allocation
and completion. Weight streaming, attention and launch of the full
model are outside the probe. Each `samples` array follows the adjacent
`order` string repeated 12 times. A is MPSGraph. B is FP32-scale
NAX. A complete probe records 77 NAX dispatches including the
correctness and warmup calls.

| Block-zero layer (N × K) | Rows | A (ms) | B (ms) | Change |
| --- | ---: | ---: | ---: | ---: |
| QKV (21504 × 5376) | 5203 | 30.779 | 28.854 | −6.25% |
| Attention output (5376 × 7168) | 5203 | 10.509 | 9.593 | −8.72% |
| FC1 (28672 × 5376) | 5203 | 40.889 | 38.407 | −6.07% |
| FC2 (5376 × 14336) | 5203 | 19.898 | 17.549 | −11.80% |
| QKV (21504 × 5376) | 5288 | 31.331 | 29.232 | −6.70% |
| Attention output (5376 × 7168) | 5288 | 10.632 | 9.714 | −8.64% |
| FC1 (28672 × 5376) | 5288 | 41.464 | 38.999 | −5.94% |
| FC2 (5376 × 14336) | 5288 | 20.077 | 17.805 | −11.31% |

The two paths matched across all 639,195,648 BF16 outputs. The
largest sampled absolute error was 0.10161 for FC2. Every sample
passed its value-dependent tolerance. The maximum timing spread
across these probes was 0.88% or less. No probe needed a repeat.

## Episode 1 · 2026-12-22 · promoted

Enable the existing FP32-scale NAX kernel for eligible projections
under the two-reference conditions above. Keep the current MPSGraph
fallback. B dispatched 1,200 NAX and eight MPSGraph Q4 calls per
timed edit. A dispatched all 1,208 on MPSGraph. Both reported depth
zero and indexed gate and norm. Both read 59,516,883,008 logical
weight bytes. The same compiled Metal library served both builds.

| Median | A | B | Change | Spread A / B |
| --- | ---: | ---: | ---: | ---: |
| Wall (s) | 53.333 | 50.401 | −5.50% | 1.17% / 0.49% |
| DiT (s) | 46.979 | 44.051 | −6.23% | 1.13% / 0.46% |
| Sampled tree peak (GiB) | 7.810 | 5.676 | −27.32% | 0.20% / 0.28% |
| DiT physical peak (GiB) | 7.798 | 5.699 | −26.92% | 0.36% / 0.98% |
| Prefetch wait (ms) | 0.527 | 0.535 | +1.42% | 3.83% / 2.25% |

Both time and peak metrics improved in all three blocks. Prefetch
wait includes queue drain. Its change was within spread. The wall
clock includes child launch, named tensor checksums and child exit.
The sampled process-tree peak can miss short-lived allocations.
DiT reports the lifetime peak. This test does not attribute the
observed savings to individual allocations.

The [raw measurements](../benchmarks/results/m5-max-36gb-two-reference-nax-v1.json)
link each edit to its hashes via `identity`. All 12 timed edits and
all controls matched. No swap growth, detected overlapping native
job or exclusions occurred. Timings apply only to the warm seed-42
request with 2,131 conditioning tokens. The other checks used
[pinned outputs](../benchmarks/results/m5-max-36gb-two-reference-v1.json)
from the same baseline executable.

- Seed 43, reversed order and lettering at 2,216 tokens used 1,200
  NAX calls. The `uncached` control also did so with fresh private
  vision and VAE cache directories and a warm modulation table.
- First fills, 2,217 tokens, low-memory and 4096² used gathered
  modulation with MPSGraph Q4 and depth zero. One reference kept
  indexed modulation, MPSGraph Q4 and depth two.
- The baseline and final builds passed 37 Release CTests and 162
  Python tests. The FP32-scale CTest now compares all output words
  at both two-reference lengths. The paired probe fails on a
  one-row fallback. The existing `--exact` mode reports that fallback.
