# Indexed modulation with two graph submissions in flight

2026-12-21 · [#102](https://github.com/phantom5125/onyx-infer/issues/102)
· baseline 7488e12 · Apple M5 Max 36 GiB · H3 W4S64

The [prior performance controls](../benchmarks/results/m5-max-36gb-indexed-reference-v1.json)
took 23.112 and 23.155 s in DiT with gathered modulation. Their
reference cache states differed. Test the same request with equal
warm caches. The prior serial operator result cannot establish a
benefit with two submissions in flight.

## Contract

A uses six gathered BF16 tensors per block. B reads the compact
[18, 5376] table inside MPSGraph RMSNorm and gated residual graphs
using int32 modality IDs. Preserve BF16 [rows, 5376] outputs,
prefetch, FP32 scales, Q4 linears, dense attention, six steps and
FP32 VAE. No extra runtime buffers, new pack or scheduling changes.
Limit B to the existing performance pipeline for one 32×32 reference
grid, 1024² output, at most 1,185 conditioning tokens, M5 Max 36 GiB,
a modulation hit, prefetch and zero weight cache.

Run Release CTest and pytest before measuring. Compare two consecutive
AdaLN blocks at 3,148 and 3,233 rows, including a dependency on the
previous residual. Require zero unequal BF16 words against synchronous
gather for both deferred variants. Alternate ABBA, BAAB, ABBA in
three blocks of 100 repetitions each. Time each pair through completion.
Require lower probe medians on both sizes.

Use one private cache set per build, one fill and one untimed
warmup. Compare fresh processes in ABBA, BAAB, ABBA order. Take
the median of the three block medians per arm. Reject overlap with
other native work and positive swap growth. Repeat if either arm's
block spread (max/min minus one) exceeds 5% for probe, DiT or wall
time. Retain all attempts. Require DiT and wall to improve in all
three blocks by direction and the median gains to exceed the larger
corresponding spread. Allow at most 1% growth in sampled process-tree
and DiT lifetime physical peaks. Keep A on insufficient evidence.

Check actual norm and gate modes, graph depth two, 1,208 MPSGraph
Q4 calls, 59,516,883,008 logical weight bytes and cache hits for
the measured teapot. Require exact conditioning, embedding, target
noise, generated latent and PNG. Include changed seed, lettering,
cold fill, two references, low-memory and 4K controls. Stop on a
mismatch. See the [reproduction commands](#reproduction).

## Reproduction

Build A and B separately in Release mode with the same compiled
Metal library and reference dependencies. Use the new probe from B.

```bash
.venv/bin/python -m pytest
ctest --test-dir .build --output-on-failure
.build/onyx-dit-modulation-probe 3148 --pipeline
.build/onyx-dit-modulation-probe 3233 --pipeline
```

The probe uses the [single-image modality layout](contract-indexed-reference.md#reproduction).
It runs two consecutive sets of RMSNorm and gated residual operations
with different compact tables. The second set consumes the first
set's final residual. Both submissions share the queue. Wait for
completion before reading any output or stopping the timer. Compare
all eight BF16 outputs against one synchronous gathered pair. The
17-row CTest runs verification only. Probe timings exclude attention,
projections, table construction and weight reads. The actual model
also schedules the next block's first norm with the preceding block.
The complete edit is the basis for the deployment decision.

For each build use distinct empty modulation, vision and VAE cache
directories. In the child set `onyx.native.DEFAULT_REFERENCE_VISION_CACHE`
to the private vision directory before calling `onyx.native.generate`.
The CLI below shows the equivalent request with its usual vision
cache. For timing use the [release measurement loop](../benchmarks/run_release_benchmarks.py)
with fresh children and the [same tensor checksums](contract-dit-warm-reference.md#reproduction)
inside the measured wall interval. Clear inherited Onyx overrides.
Check vision hits on stderr and the reference VAE status in the JSON.

```bash
prompt="$(.venv/bin/python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')"
.venv/bin/python -m onyx.native --priority performance \
  --models artifacts/models/h3-w4 --native-bin "$binary" \
  --width 1024 --height 1024 --seed 42 --prompt "$prompt" \
  --reference site/assets/gallery/teapot-1024.jpg \
  --reference-vae-cache "$posterior" --modulation-cache "$cache" \
  --measure-dit --output "$png"
```

Test the stored lettering prompt with seed 777 and the teapot with
seed 43. Add `site/assets/gallery/moka-pot-w4.jpg` as a second
reference and repeat in reverse order. Check low-memory priority
and the teapot-4096 request separately with the single teapot image.
Exclude all these controls from speed claims. In the raw record each
`identity` points to the shared hashes in `identities`. In each probe
block repeat the corresponding `probe_orders` entry 100 times to read
the 400 successive pair durations in milliseconds.

## Episode 1 · 2026-12-21

| Median | A gathered | B indexed | Change |
| --- | ---: | ---: | ---: |
| Two AdaLN blocks at 3,148 rows, ms | 13.4914 | 7.0564 | −47.70% |
| Two AdaLN blocks at 3,233 rows, ms | 13.8471 | 7.2593 | −47.58% |
| DiT, s | 23.2900 | 22.8493 | −1.89% |
| Full edit, s | 28.3561 | 27.8544 | −1.77% |
| DiT lifetime physical peak, GiB | 10.149 | 9.734 | −4.09% |
| Sampled process-tree peak, GiB | 10.198 | 9.758 | −4.31% |

| Order | A wall, s | B wall, s | A DiT, s | B DiT, s |
| --- | ---: | ---: | ---: | ---: |
| ABBA | 28.3689 | 27.8544 | 23.2866 | 22.8377 |
| BAAB | 28.3561 | 27.8367 | 23.3238 | 22.8493 |
| ABBA | 28.3556 | 27.9363 | 23.2900 | 22.8927 |

Both probe layouts matched every BF16 word. All three paired blocks
improved both full times and both peaks. Maximum between-block spread
was 0.358% for wall time and 0.241% for DiT. All 12 timed edits
matched the original hashes. Both arms hit all three caches, read
59,516,883,008 logical weight bytes and used 1,208 MPSGraph Q4 calls
at depth two. No measured blocks were excluded. No positive swap
deltas or overlapping native processes were detected. The isolated
pair timings cannot be extrapolated across the model because they
exclude projection, attention and streaming work.

[Raw samples, identifiers and controls](../benchmarks/results/m5-max-36gb-pipelined-reference-v1.json)

Promote B only within the stated performance limits. Both builds
matched on seed 43 and the 1,185-token lettering control. A separate
`uncached` control used an empty vision directory, omitted
`--reference-vae-cache` and kept the modulation hit. B selected
indexed modulation and reproduced the same output. First fills,
two images in both orders and 4096² stayed gathered. Changing image
order changed both the reference patches and the generated latent,
with matching results between builds for each order. Low-memory
remained serial and indexed on the warm single-reference control.

Local verification passed 162 Python tests on both builds, 32
Release CTests on A and 33 on B. The new pipeline test checks both
deferred variants against the synchronous gathered reference.
