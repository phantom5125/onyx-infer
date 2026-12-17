# Release low-memory text scales at layer boundaries

2026-12-17 · [#74](https://github.com/phantom5125/onyx-infer/issues/74)
· baseline ca2840d · one experiment

The [two-job study](contract-text-pair.md) found 1,523,712,000 bytes of
FP32 scale payload for 350 W4 projections across 50 layers. The single
encoder also streams each layer once. The earlier low-memory 1024²
[release sample](../benchmarks/results/current-release.json) spent 3.827 s
in text with a 26.120 s launcher wall. DiT accounted for most of the
full peak. Target text process footprint as the primary metric.

Compare Release A retaining scales to B releasing only the completed
layer's scale entries. Limit B to explicit low-memory single-input text,
including prepared references. Keep the W4S64 pack, BF16 operations and
all other paths fixed. Do not change the weight budget or add buffers.

Use M5 Max 36 GiB, serial reads and individual submissions. Run CTest and
pytest, then warm both binaries. Time the 69-token teapot and the ordered
moka pot / teapot vision fixture in fresh text processes. Check eight
copies of the prompt separately. Require matching embedding SHA-256 and
unchanged profiled read counts and bytes. Run complete 1024² low-memory
seed-42 teapot replays with warm modulation, dense DiT and FP32 VAE.
Require published PNG, latent, dispatches and read bytes. Use ABBA, BAAB,
ABBA per timed workload and median of three block medians. Exclude
positive swap growth and competing native stages. Repeat a series on
more than 5% wall spread per arm (maximum block median / minimum − 1).
Require lower text physical peak in every block, no wall regression
outside the larger arm's spread and no complete peak increase over 5%.
Keep current behavior if these gates fail.

## Reproduction

Use the same H3 W4S64 package as the [paired text study](contract-text-pair.md)
and the [1024² teapot request](../benchmarks/requests/teapot-1024.json).
The source trees at ca2840d and the merge commit cadf68d are identical.
Build A and B with the same Release options and MLX package. Both used
the same compiled Metal library. Run `ctest --test-dir .build --output-on-failure`
and `python -m pytest` on the candidate.

Use the environment and input preparation in the [QKV study](contract-text-qkv.md)
without its patch or graph overrides. Tokenize the teapot prompt without
special tokens, once and eight times separated by spaces. For the third
fixture use prompt IDs 2345 and 3456, seed 42 and the gallery moka pot
then teapot. Verify the prepared token and vision hashes in the report.
Pass the prepared vision file only for the reference case.

```bash
"$binary" text --model artifacts/models/h3-w4/text_encoder.onxpack \
  --profile low-memory --weights stream --no-prefetch-weights \
  --tokens "$tokens" --output "$embedding"
```

Run once with `ONYX_PROFILE=1` per binary and input for weight counters.
Exclude profiles from timing. The 552-token case checks parity only.
Time fresh child processes through exit and hash the files afterwards.
Measure complete requests with `benchmarks/run_release_benchmarks.py`'s
`measure` function, passing the two executable paths, separate warmed
modulation directories, `low-memory` and the teapot request. Clear inherited
`ONYX_*` variables. Use the release footprint monitor in both comparisons.
Its text peak covers only the native text process. Its complete peak
includes the launcher and its children. No end-to-end reference edit
or 4K measurement is included.

## Standalone encoder measurements

| Input | A peak GiB | B peak GiB | A wall s | B wall s |
| --- | ---: | ---: | ---: | ---: |
| 69 tokens | 3.734 | 2.371 | 3.147 | 2.578 |
| 2,064 tokens including 2,048 vision rows | 4.326 | 2.979 | 6.180 | 5.473 |

Both inputs used less memory on B in every block. Peak fell 36.50% and
31.13% respectively. Standalone wall fell 18.06% and 11.44%. Both arms
read 13,714,457,600 bytes in 900 weight store calls per profiled input,
excluding token rows, headers and vision. All embedding hashes matched
the corresponding archived controls. The standalone series ran consecutive
text stages. A full request also reads transformer and decoder weights
between text stages, so the standalone wall deltas cannot be added to a
complete request.

## Episode 1 · 2026-12-17 · accept for low-memory text only

The change met the text peak objective. The full 1K run showed no
overall memory saving or speedup. B was 0.39% slower at the median and
lost two of three image blocks, within A's 1.05% spread. The DiT child
alone peaked at 6.334 GiB on A and 6.346 GiB on B. Keep other profiles
and the reusable DiT scales unchanged.

| Complete 1K, medians | A | B |
| --- | ---: | ---: |
| Text stage s | 3.772 | 3.779 |
| DiT stage s | 21.152 | 21.252 |
| Launcher wall s | 26.487 | 26.589 |
| Process tree peak GiB | 6.392 | 6.392 |

All 12 warm-modulation replays reproduced the published latent and PNG.
Each ran 1,208 MPSGraph DiT Q4 projections and read 59,514,797,120 DiT
weight bytes. None of the 36 timed samples across the three series had
positive swap growth or detected competing native stages. All wall
spreads were below 3%. Separate performance-priority checks matched the
archived single teapot and paired teapot / moka pot embeddings. The pair
still read one encoder payload. These checks validate parity only.

[Raw profiles, timings and validation hashes](../benchmarks/results/m5-max-36gb-low-memory-text-scales-v1.json)
