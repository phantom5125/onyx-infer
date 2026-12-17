# One text weight scan for two distinct prompts

2026-12-17 · [#69](https://github.com/phantom5125/onyx-infer/issues/69) · b3664de · one experiment

The [previous 1K trial](contract-text-qkv.md) counted 13,714,457,600 bytes
for a 69-token encoder pass and measured 2.2006 s inside a complete request
with text graph batching. Test whether sharing the streamed weights of one
layer between two ready jobs reduces the time to both PNGs. Keep independent
BF16 hidden states, rotary tables, attention and noise. Allow two graph
sessions and one current layer in addition to depth-one prefetch and the
usual scale cache. Keep the H3 W4S64 pack and all arithmetic unchanged.

Test three schedules on M5 Max 36 GiB, Release. A runs two serial jobs.
C encodes both independently before either DiT. B encodes both layer by
layer before either DiT. All use batched text graph submission, MPSGraph
linears, no text cache, streaming with depth-one prefetch, dense performance
DiT, warm modulation and FP32 VAE. Use the 1024² teapot and moka pot with
seeds 42 and 43. Reverse job order in block two. Compare three symmetric
blocks ABC CBA, BCA ACB and CAB BAC. Also test an eightfold teapot prompt,
invalid second input and cancellation. Require identical individual BF16
files, latents and PNGs against serial controls, exactly one encoder scan
for B and unchanged dispatch counts across jobs.

Run Release CTest and pytest. Measure native stage processes from the first
text launch through the second PNG. Record the first PNG separately, stage
wall, counted reads, physical footprint and overlap. Discard interference
or positive swap. Repeat a series if either arm's block medians spread by
more than 5% (maximum divided by minimum minus one). Require B to beat
both controls on pair wall in each block with median gains above observed
spread and sampled peak within 10% of A. Treat a win as evidence for an
opt-in two-job path only. Preserve single-job behavior and defaults.

### Conditional second episode

The shared warmup peaked at 5.95 GiB during text, above the roughly
4.8 GiB serial peak. If the first series confirms a peak regression over
10%, test the same pair schedule with layer-scoped scale retention.
The 350 scale ranges consumed by the first 50 layers total 1,523,712,000
bytes in the local pack. Erase each layer's scale entries after both
blocking graph submissions complete. Keep A and C unchanged. Repeat the
same protocol and gates with a separate binary. Stop after this variant.

## Reproduce

Use a clean checkout at b3664de with the same H3 W4S64 pack as
[the QKV control](../benchmarks/results/m5-max-36gb-text-qkv-v1.json).
The package report identifies the text pack by SHA-256
`763b8d09c260a8bcbe664edb53a67322a74c1a61839d527c69225f0f18ea0792`.
Copy the [patch](../benchmarks/patches/text-pair-b3664de.patch) and
[runner](../benchmarks/kernel-experiments/text_pair.py) from this report
into the matching paths in that checkout. From the repository root, with
the project Python environment and Metal compiler available, run

```sh
git apply benchmarks/patches/text-pair-b3664de.patch
cmake -S . -B .build -DCMAKE_BUILD_TYPE=Release
cmake --build .build -j 6
ctest --test-dir .build --output-on-failure
python -m pytest
python benchmarks/kernel-experiments/text_pair.py --native .build/onyx-native --output pair.json
```

This reproduces the second episode. To reproduce the first, remove the
scale erasure loop and its comment from `WeightStore::end_text_layer`
before building. Use a fresh output file for each run. The patch is a
benchmark fixture for trusted inputs and separate temporary output files.
The shipping binary does not implement these pair flags. The trial checks
cancellation at layer ten before either output write. It does not test
interruption between the two writes or implement atomic pair publication.

Each job gets its own token IDs, graph session, position tables and latent
noise. Both jobs complete layer i before sharing ends for that layer. The
encoder weight counter covers streamed tensor and scale payload, excluding
header and token embedding row reads. It does not measure SSD traffic.
Standalone stage processes use `--profile performance` with
`ONYX_TEXT_GRAPH_BATCH=1` and `ONYX_TEXT_PREFETCH_DEPTH=1` in all arms.
The public priority launcher normally clears these environment variables.

Prepare token IDs and seeded noise outside the timer. Measure until the
native VAE has written the PNG and exited, including process startup and
monitor overhead. Hash outputs after both images. Report the largest
sampled physical footprint of the sequential native processes in each
pair, excluding the Python driver. Each reported value is the median
of three within-block medians. Blocks use the same seeds in both orders.
The extra long control uses eight teapot prompts separated by spaces,
seed 44, followed by the short teapot. It tests correctness only.

## Episode 1 · 2026-12-17 · REJECTED

B retained the ordinary scale cache. It cut time to both PNGs by 12.26%
versus serial generation but raised the peak by 20.67%, exceeding the 10%
limit. First-image latency rose by 0.186 s. [Raw observations](../benchmarks/results/m5-max-36gb-text-pair-v1.json)

| Schedule | First PNG s | Both PNGs s | Text s | Peak GiB |
| --- | ---: | ---: | ---: | ---: |
| A serial | 10.731 | 21.801 | 4.409 | 4.863 |
| C independent upfront | 12.028 | 20.242 | 3.493 | 4.830 |
| B shared | 10.917 | 19.127 | 2.375 | 5.868 |

## Episode 2 · 2026-12-17 · PROMOTED_CANDIDATE

The layer-scoped version met the trial gates. Both PNGs finished 12.49%
sooner than A and 5.59% sooner than C. The first PNG arrived 187 ms later
than A. Peak physical footprint rose 1.98% versus A. This is evidence for
an explicit pair option when two jobs are already ready. The runtime and
single-image defaults remain unchanged. [Raw observations](../benchmarks/results/m5-max-36gb-text-pair-v2.json)

| Schedule | First PNG s | Both PNGs s | Text s | Peak GiB |
| --- | ---: | ---: | ---: | ---: |
| A serial | 10.744 | 21.846 | 4.436 | 4.809 |
| C independent upfront | 12.026 | 20.249 | 3.497 | 4.820 |
| B shared | 10.931 | 19.118 | 2.370 | 4.904 |

| Order | A pair s | C pair s | B pair s |
| --- | ---: | ---: | ---: |
| ABCCBA | 21.846 | 20.249 | 19.118 |
| BCAACB | 21.861 | 20.129 | 19.075 |
| CABBAC | 21.841 | 20.261 | 19.156 |

Both episodes matched the serial embedding, latent and PNG hashes for
every job. The teapot also matched the published 1K replay. The shared
pass read 13,714,457,600 encoder bytes instead of 27,428,915,200 per pair.
All arms ran 700 MPSGraph Q4 encoder projections per pair. Each timed
DiT read 59,514,797,120 bytes and ran 1,200 NAX FP32-scale and eight
MPSGraph Q4 projections. All 36 measured pairs had zero detected native
overlap and no swap growth. Neither episode required exclusions.
The invalid second token and cancellation tests left no embeddings.
No claims for 4K, references, other devices or the public launcher.
