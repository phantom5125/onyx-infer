# Pair indexed residuals with their following norms

2026-12-22 · [#108](https://github.com/phantom5125/onyx-infer/issues/108)
· 715db73 · M5 Max 36 GiB · H3 W4S64

The [previous split study](../benchmarks/results/m5-max-36gb-two-reference-submission-v1.json)
measured 46.790 s in DiT out of 53.133 s wall time and 7.811 GiB
sampled tree peak for stock. Waiting before the MLP still increased
tree peak by 13.59%. The isolated 5,203-row probe with attention and
MLP results supplied took 7.821 ms individually and 6.520 ms in pairs.

Try keeping the large projections synchronous. Submit the attention
residual and norm2 together, then the MLP residual, next table
concatenation and norm1 together. Wait after each group. Keep the
initial norm and final residual separate on each sampling step.
Limit the change to warm performance edits with two 32×32 reference
grids at 1024² through 2,216 conditioning tokens on this device.
Keep prefetch, retained scales, zero weight cache, six PDD evaluations,
dense attention and FP32 VAE. Preserve BF16 [rows, 5376] activations
and results, BF16 [18, 5376] tables, int32 indices and FP32 scales.
No new runtime buffers, options, formats or cache changes.

## Validation and decision

Run both Release builds with the same Metal library. Require all
CTest and pytest checks before timing.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label resnorm
for rows in 5203 5288; do
  .build/onyx-dit-modulation-probe "$rows" --split
done
```

Use the [submission procedure](contract-two-reference-submission.md#reproduction)
and [full edit recipe](contract-two-reference.md#reproduction).
The probe supplies prebuilt tables and measures four operations
through completion. Require bitwise equality of all four BF16 outputs
and lower isolated medians at both sizes. Check the actual graph mode
and depth, 1,208 MPSGraph Q4 calls, 59,516,883,008 logical weight
bytes and equal cache hits on the timed edits. Require exact agreement
with [pinned hashes](../benchmarks/results/m5-max-36gb-two-reference-v1.json)
for conditioning, embeddings, noise, latent and PNG. Check first fills,
seed 43, reversed order, lettering, 2,217 tokens, one image and
low-memory. Verify 4096² fallback before shipping a runtime change.

Run teapot-1024 seed 42 with Moka pot then teapot. Use private caches
and exclude one warmup per arm after filling. Rotate ABBA, BAAB, ABBA
with 100 repetitions per block for the probe and one for full edits.
A submits individually. B pairs residuals and norms. Use medians of
block medians. Exclude overlap and swap growth. Repeat timing series
above 5% spread (max/min minus one per arm). Retain exclusions.
Require lower wall and DiT time in all three blocks and median gains
above the larger corresponding spread. Allow at most 1% growth in
both sampled process-tree and DiT lifetime physical peaks. Retain
stock on uncertainty.

## Episode 1 · 2026-12-22 · rejected

Keep individual submissions. All three pairs of block medians favor
the candidate for speed, but the gains fall within the observed
spread. The DiT peak also exceeds the 1% growth allowance.

| Metric | A individual | B grouped | Change | Spread A / B |
| --- | ---: | ---: | ---: | ---: |
| Four operations, 5,203 rows (ms) | 7.959 | 6.654 | −16.39% | 0.41% / 0.41% |
| Four operations, 5,288 rows (ms) | 8.055 | 6.734 | −16.40% | 0.37% / 0.36% |
| Wall (s) | 53.371 | 53.104 | −0.50% | 0.53% / 1.11% |
| DiT (s) | 47.028 | 46.763 | −0.56% | 0.61% / 1.15% |
| Sampled tree peak (GiB) | 7.812 | 7.854 | +0.54% | 0.11% / 0.32% |
| DiT physical peak (GiB) | 7.779 | 7.860 | +1.03% | 0.66% / 0.21% |

The wall differences narrowed from 476 ms to 181 ms to 84 ms
across the three blocks. The first attempt at block one stopped
after the third sample when swap usage grew by 5,046,272 bytes.
The [raw data](../benchmarks/results/m5-max-36gb-two-reference-resnorm-v1.json)
retain the partial block under `excluded`. All 12 accepted edits
had zero swap growth and no other detected native job. Wall time
includes child launch and tensor checksums. The process-tree metric
samples physical memory and can miss short peaks.

To reproduce B, apply the [standalone patch](../benchmarks/patches/two-reference-resnorm-715db73.patch)
with `git apply` to 715db73 and rebuild. The patch changes only
the runtime. The additional 5,203-row verification test in this PR
uses the existing `--split` probe with prebuilt tables. The runtime
groups the existing table concatenation between the MLP residual
and the next norm. Neither large projection runs inside a batch.
The experimental DiT stage reports `residual-norm` and depth one.
In the raw data, `split` identifies the isolated probe order only.
It does not select the larger split batches from #106. Each probe
array follows its corresponding `probe_orders` entry repeated 100
times. Each edit links to its hashes by `identity`.

Both probe lengths matched all four BF16 results. The timed edits
and first fills matched every pinned hash. The seed-43, reversed
order and 2,216-token lettering controls also matched. At 2,217
tokens and in low-memory mode the candidate used gathered modulation
and depth zero. One reference kept depth two. Control hashes came
from the earlier two-reference study with the same stock executable.
The change stays experimental, so no 4K comparison was run.

The baseline passed 36 Release CTests. Both the experimental and
final builds passed 37 with the new verification test. All three
passed 162 Python tests. The final inference executable and compiled
Metal library are byte-identical to the baseline.
