# Graph submission boundaries for two H3 references

2026-12-21 · [#106](https://github.com/phantom5125/onyx-infer/issues/106)
· baseline bfec33c · M5 Max 36 GiB · H3 W4S64

The [prior comparison](contract-two-reference.md) measured 46.751 s
in DiT out of 53.048 s total at 5,203 rows with a 7.816 GiB tree
peak. Test whether fewer synchronous waits reduce latency without
extending the lifetime of too many Metal allocations.

A submits individual operations. B uses the existing one-block
mode and waits for each block. If B grows the peak, compare C
against A separately. C also waits before the MLP. No depth two
for this workload. Constrain selection to the existing performance
path for warm indexed modulation with two 32×32 references at 1024²,
up to 2,216 conditioning tokens, MPSGraph Q4, prefetch, no weight
cache and exactly 36 GiB on M5 Max. Preserve the [18, 5376] BF16
tables, int32 tags, BF16 [rows, 5376] activations, FP32 scales,
attention, six PDD evaluations, RNG, cache policy and FP32 VAE.
No new runtime buffers, formats or user options.

## Decision

Gate timing on Release CTest and pytest. Check bitwise BF16 equality
of both residual and both norm outputs at 5,203 and 5,288 rows. Time
indexed graphs through completion with individual waits versus the
candidate boundaries. Require lower isolated medians. Check the
effective graph mode and depth on full edits, 1,208 MPSGraph Q4
calls, 59,516,883,008 logical weight bytes and reference cache hits.
Require exact conditioning, embedding, noise, latent and PNG hashes.
Check first fills, changed seed, reversed order, lettering, 2,217
tokens, low-memory and one reference against the pinned prior outputs.

Use the 1024² teapot request with seed 42, Moka pot first, teapot
second. Warm private caches, then one excluded warmup per arm.
Rotate ABBA, BAAB, ABBA. Repeat each order 100 times per block for
the isolated probe, once for full edits. Compare medians of three
block medians. Exclude overlap or swap growth. Repeat on spread
over 5% (max/min minus one per arm for probe, DiT or wall time).
Retain exclusions. Require lower DiT and wall in every block with
median gains exceeding the larger corresponding spread. As in the
previous study, allow at most 1% growth in sampled process-tree and
DiT lifetime physical peaks. Retain A if evidence is insufficient.

## Reproduction

Use separate Release binaries and the same compiled Metal library for
all arms. Start from bfec33c and use the experimental selector patches
linked below independently. The patch changes only the two-reference
selection on a modulation hit. The managed performance setting ignores
environment overrides. Check both the execution record's graph depth
and the native DiT stage's `graph_batch_mode`. Depth one alone does
not distinguish `1` from `split`.

Run the new probe from this change with the GPU idle.

```bash
.venv/bin/python -m pytest
ctest --test-dir .build --output-on-failure
for rows in 5203 5288; do
  .build/onyx-dit-modulation-probe "$rows" --block
  .build/onyx-dit-modulation-probe "$rows" --split
done
```

Use the previous [two-reference modality layout](contract-two-reference.md#reproduction).
The probe supplies synthetic attention and MLP results. It performs
the attention residual, second norm, MLP residual and the next
block's first norm in native order. Compare all four outputs against
indexed per-operation submission. Each sample includes completion.
The block variant waits after all four graphs. The split variant
also waits after the second graph. Each of three timing blocks repeats
its order 100 times after 12 initial warmups and three before each
block. This measures the effect of grouping those four graph calls.
Projections, attention, table construction and prefetch are absent,
so the model's physical peak and wall time require full edits.

Follow the [full-edit procedure](contract-two-reference.md#reproduction)
with a new private cache set for each build. Check vision and VAE
cache hits for both images and the modulation payload checksum. The
release timing loop includes child launch, checksums of named tensor
payloads and child exit. The DiT peak is the lifetime physical peak,
while the process-tree peak is sampled. The prefetch wait counter
includes queue drain. Controls outside the timed series compare
against [pinned hashes](../benchmarks/results/m5-max-36gb-two-reference-v1.json)
from the same stock runtime. They do not establish performance.

## Episode 1 · 2026-12-21 · whole block rejected

The [whole-block patch](../benchmarks/patches/two-reference-block-bfec33c.patch)
reduced full wall time from 53.132 to 47.835 s (−9.97%) but increased
tree peak by 17.15% and DiT peak by 17.55%. All three blocks exceeded
the peak budget. The first attempt at block one stopped on a 524,288
byte swap increase during B. Keep that partial block and use the
fresh complete repeat. All output hashes matched. Reject whole-block
submission and test split submission separately against stock.

## Episode 2 · 2026-12-21 · split rejected

The [split patch](../benchmarks/patches/two-reference-split-bfec33c.patch)
reduced wall time by 6.10%. The sampled tree peak rose by 8.14%,
13.75% and 12.37% across the blocks. Candidate tree and DiT peak
spreads were 5.22% and 5.04%. The precise size of the memory penalty
varies, but every block exceeded the 1% allowance. No timing series
exceeded 5% drift. No split blocks were excluded.

| Median | A individual | B whole block | A fresh baseline | C split |
| --- | ---: | ---: | ---: | ---: |
| Indexed operations, 5,203 rows (ms) | 7.481 | 5.833 | 7.821 | 6.520 |
| Indexed operations, 5,288 rows (ms) | 7.623 | 5.916 | 7.921 | 6.600 |
| Full wall (s) | 53.132 | 47.835 | 53.133 | 49.895 |
| DiT (s) | 46.805 | 41.509 | 46.790 | 43.540 |
| DiT physical peak (GiB) | 7.828 | 9.201 | 7.840 | 8.864 |
| Sampled tree peak (GiB) | 7.832 | 9.176 | 7.811 | 8.873 |
| Prefetch wait (ms) | 0.524 | 39.004 | 0.488 | 0.504 |

Each comparison used its own stock series. The whole-block prefetch
wait varied substantially (block medians of 39.00, 6.77 and 68.77 ms).
Treat the counter as diagnostic. There was no GPU trace to attribute
the peak to particular buffers or the timing to driver behavior.
The isolated split comparison saved 16.64% at 5,203 rows with the
large projection and attention results supplied as inputs. This
motivates testing a narrower boundary around only the residual
and normalization graphs in a separate experiment.

Keep individual submissions. Two candidates missed the memory gate.
Neither patch is part of the runtime build. The new probe switches
affect the benchmark executable only. Apply one patch per clean
checkout with `git apply` to reproduce the two experimental builds.

[Raw measurements and exclusions](../benchmarks/results/m5-max-36gb-two-reference-submission-v1.json)
store each comparison under its own mode. Within both comparisons
`A` is stock and `B` is the experimental arm, including C in the
split comparison. Each `identity` links to shared tensor and PNG
hashes. Each probe array uses the corresponding `probe_orders`
entry repeated 100 times. Each `wait_ms` is derived from the
native prefetch wait counter in nanoseconds.

Both candidates reproduced all pinned hashes on the 24 accepted
timed edits and the separate seed-43, reversed-order, lettering,
long prompt, single-image, low-memory and first-fill controls.
At 2,216 tokens both experimental modes reported depth one. Adding
one token retained depth zero and gathered modulation. One image
retained depth two. The stock build passed 34 Release CTests and
the experimental builds passed 36, including both new 17-row
submission checks. All three passed 162 Python tests.
