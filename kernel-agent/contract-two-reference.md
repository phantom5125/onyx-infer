# Indexed AdaLN for two ordered references

2026-12-21 · [#104](https://github.com/phantom5125/onyx-infer/issues/104)
· baseline ee59961 · M5 Max 36 GiB · H3 W4S64

The [previous controls](../benchmarks/results/m5-max-36gb-pipelined-reference-v1.json)
spent 48.609 and 48.687 s in DiT out of 54.839 and 54.974 s with two
warm references in Moka-pot-first order. Use that order and the
seed-42 teapot prompt for timing. Keep both images and their labels
in order. A gathers six expanded BF16 tensors. B reads the compact
[18, 5376] modulation table inside both RMSNorm and residual graphs.
Preserve BF16 [rows, 5376] results, int32 modality IDs, prefetch,
retained scales, MPSGraph Q4, dense attention, six evaluations and
FP32 VAE. Keep graph depth zero. No new runtime buffers or formats.

## Decision

Limit B to performance priority on M5 Max 36 GiB with 1024² output,
two 32×32 reference grids, at most 2,216 conditioning tokens, a
modulation cache hit, prefetch and zero weight cache budget.
Run Release CTest and pytest first. Compare all BF16 words in the
four operator outputs at 5,203 and 5,288 rows. Require zero differences
and lower operator medians at both lengths. Require exact conditioning,
embedding, noise, latent and PNG hashes. Check a different seed,
lettering, reversed order, first fills, low-memory, one reference
and out-of-scope cases.

Fill isolated caches per arm and run one excluded warmup each.
Measure fresh processes in ABBA, BAAB, ABBA order. For the probe
repeat each order 100 times per block. Compare medians of the three
within-block medians. Exclude swap growth and overlap with other
native jobs. Repeat on probe, DiT or wall spread over 5% (max/min
minus one per arm). Require DiT and wall improvements in all blocks
and median gains beyond the larger spread in each metric. Allow
at most 1% growth in sampled tree and DiT lifetime physical peaks.
Retain A on insufficient evidence. Keep all attempts.

## Reproduction

Build both revisions separately in Release mode using the same
compiled Metal library. From B run the synchronous probe with the
measured modality layouts.

```bash
.venv/bin/python -m pytest
ctest --test-dir .build --output-on-failure
.build/onyx-dit-modulation-probe 5203
.build/onyx-dit-modulation-probe 5288
```

For each reference, use five text tags followed by 1,026 vision
and delimiter tags. Append 69 or 154 prompt tags, 2,048 reference
tags and 1,024 target tags. Check the hash of the int32 conditioning
tags against the actual model inputs. The 5,203-row CTest runs
verification only. Probe times include two norms, two residuals and
any standalone modulation gather. They exclude projection, attention,
table creation and weight reads. For each block in the raw arrays
repeat the corresponding entry in `probe_orders` 100 times to read
the 400 successive durations in milliseconds.

Use the [release measurement loop](../benchmarks/run_release_benchmarks.py)
with one private cache set per arm. Clear inherited Onyx overrides.
Set `onyx.native.DEFAULT_REFERENCE_VISION_CACHE` in the child to
the build's private vision directory before calling
`onyx.native.generate`. The CLI equivalent below uses the normal
vision cache location. Hash named safetensors payloads before child
exit as in the [single-reference procedure](contract-dit-warm-reference.md#reproduction).
Include hashing and process startup in wall time. Check the vision
cache log, VAE cache statuses and modulation payload digest on every
edit. Verify the table file stays unchanged on each hit.

```bash
prompt="$(.venv/bin/python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')"
.venv/bin/python -m onyx.native --priority performance \
  --models artifacts/models/h3-w4 --native-bin "$binary" \
  --width 1024 --height 1024 --seed 42 --prompt "$prompt" \
  --reference site/assets/gallery/moka-pot-w4.jpg \
  --reference site/assets/gallery/teapot-1024.jpg \
  --reference-vae-cache "$posterior" --modulation-cache "$cache" \
  --measure-dit --output "$png"
```

Repeat separately with seed 43, both images reversed, only the teapot,
low-memory priority and the 4096² teapot request. Use the stored
lettering prompt with seed 777 and append ` Yes` for the 2,217-token
fallback. For the `uncached` control start with empty vision caches,
omit the VAE cache flag and keep the modulation hit. Controls do not
enter the timing medians. The raw record uses `identity` to link each
run to its tensor and image hashes in `identities`.

## Episode 1 · 2026-12-21

| Median | A gathered | B indexed | Change |
| --- | ---: | ---: | ---: |
| AdaLN, 5,203 rows (ms) | 16.4257 | 10.5063 | −36.04% |
| AdaLN, 5,288 rows (ms) | 16.6013 | 10.6281 | −35.98% |
| DiT (s) | 48.7270 | 46.7512 | −4.05% |
| Full edit (s) | 55.0183 | 53.0479 | −3.58% |
| DiT lifetime physical peak (GiB) | 8.123 | 7.808 | −3.88% |
| Sampled process-tree peak (GiB) | 8.140 | 7.816 | −3.98% |

| Order | A wall, s | B wall, s | A DiT, s | B DiT, s |
| --- | ---: | ---: | ---: | ---: |
| ABBA | 54.8110 | 52.6531 | 48.5342 | 46.3764 |
| BAAB | 55.0183 | 53.1075 | 48.7270 | 46.8313 |
| ABBA | 55.0415 | 53.0479 | 48.7403 | 46.7512 |

The first two 5,203-row probe attempts exceeded the spread limit.
The third passed, as did the first 5,288-row attempt. All probes had
zero unequal BF16 words. The initial stock cache fill coincided with
393,216 bytes of swap growth. Exclude it and start again with new
empty caches. The [raw results](../benchmarks/results/m5-max-36gb-two-reference-v1.json)
retain the rejected attempts and the excluded fill.

All 12 timed edits matched the prior Moka-pot-first conditioning,
embedding, noise, latent and PNG hashes. Both arms hit both reference
caches for both images and loaded the modulation table. Each run
reported 1,208 MPSGraph Q4 projections and 59,516,883,008 logical
weight bytes. All three blocks improved wall time, DiT and both
peaks. Wall spread was at most 0.864% and DiT spread was at most
0.981%. No timed blocks showed swap growth or detected overlap
with other native jobs. No timed blocks were excluded.

Promote B within the specified two-image limits. The lettering case
at 2,216 tokens selected indexed modulation. Adding one token kept
gathered modulation. Both builds matched at both lengths, with seed
43, with reference caches cold but modulation warm, and when reversing
the two images. Changing image order changed the reference patches
and generated latent. The single-image control kept depth two. First
fills, low-memory two-image edits and 4096² retained gathered modulation.

The original control harness expected only one VAE bypass entry in
low-memory mode. The actual result had one entry per image. Correct
the harness, recheck the captured A record and compare with B. This
control did not enter any timing statistic. Local checks passed
162 Python tests on both builds, 33 Release CTests on A and 34 on B.
