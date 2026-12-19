# Serial DiT buffers without a modulation cache

2026-12-19 · [#88](https://github.com/phantom5125/onyx-infer/issues/88)
· baseline 8738e64 · one candidate

The [serial DiT experiment](contract-dit-serial-buffers.md) enabled
bounded projection buffers after loading or saving modulation tables.
Its single disabled-cache control took 31.324 s with a 6.459 GiB
tree peak. The first-fill median was 28.408 s and 5.259 GiB. These
different workloads motivate a direct comparison.

## Gates

Compare A (retain scales) and B (reuse the private pair and release
main-block scales) with `--no-modulation-cache`. Limit B to the same
M5 Max 36 GiB, H3 W4S64, 1024² low-memory, text-only, zero-cache,
serial MPSGraph scope as the hit and first-fill paths. Keep eager
in-memory modulation, the refiner, all six evaluations, dense attention
and FP32 VAE. Do not extend to unavailable caches, failed saves,
prefetch, batching or performance mode.

Run pytest and CTest. Warm both Release builds, then time complete
seed-42 teapot requests in ABBA, BAAB and ABBA order. Compare medians
of the three within-block medians. Exclude and repeat blocks with
positive swap growth or native overlap. Repeat the series if either
wall spread exceeds 5% across block medians (maximum / minimum − 1).
Require lower wall and DiT time in every block with median savings
beyond the larger arm spread for each metric. Both process tree and
DiT physical peaks must fall in every block. Reject on any parity loss.

Require release PNG and latent SHA-256, disabled status, no modulation
file, 1,208 MPSGraph FP32 Q4 calls and 85,656,876,608 / 91,677,996,608
logical transformer read bytes. Profile separately to check 200
main-block projections, with six weight reads per matrix and one vs
six scale reads. Check successful fill, hit, a failed save and the
performance path independently. Keep OS file caching intact.

## Reproduction

Use separate Release builds with MLX and compiled Metal as in the
[serial buffer study](contract-dit-serial-buffers.md). A matches its
C executable byte for byte. Both builds use the same Metal library.
Run `ctest --test-dir .build --output-on-failure` and
`.venv/bin/python -m pytest` on each tree.

```bash
prompt="$(.venv/bin/python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')"
.venv/bin/python -m onyx.native --priority low-memory \
  --models artifacts/models/h3-w4 --native-bin "$binary" \
  --width 1024 --height 1024 --seed 42 --prompt "$prompt" \
  --measure-dit --output "$output" --no-modulation-cache
```

Use the [release runner's](../benchmarks/run_release_benchmarks.py)
`measure` procedure, replacing the cache directory option and its
argument with `--no-modulation-cache`. Check the launcher's null cache
directory, disabled status and empty prune list. Measure wall through
exit. Sample process tree footprint and separately record the lifetime
DiT peak. Clear inherited `ONYX_*` overrides. Only the separate read
diagnostics set `ONYX_DIT_WEIGHT_PROFILE=1`. Aggregate direct reads
for the four main-block projections in each of 50 blocks.

On B, repeat with `--modulation-cache` pointing to a new directory
twice, then to an existing regular file to force a failed save. Verify
the first saved table using the [first-fill checks](contract-dit-cold-scales.md#reproduction).
Check that the hit leaves that file unchanged and that the failed save
leaves its sentinel intact. Run a separate performance request with
caching disabled. These controls are for parity only.

## Episode 1 · 2026-12-19 · enable reuse with caching disabled

| Full request | A | B | Change | A / B spread |
| --- | ---: | ---: | ---: | ---: |
| Wall s | 31.1965 | 28.0929 | −9.95% | 0.82% / 0.50% |
| DiT s | 25.8553 | 22.7321 | −12.08% | 1.16% / 0.65% |
| Tree peak GiB | 6.4517 | 5.2408 | −18.77% | 0.13% / 0.65% |
| DiT peak GiB | 6.4007 | 5.2012 | −18.74% | 0.65% / 1.12% |

All four metrics improved in all three blocks. Wall and DiT savings
exceeded their respective spreads. The tree peak is sampled, so the
lifetime child peak can briefly exceed it. There were no excluded
blocks, detected overlapping native stages or positive swap deltas.

The two diagnostic runs each read the 200 main-block W4 matrices
six times (57,802,752,000 bytes). Scale reads rose from 200 to 1,200
calls and from 1,204,224,000 to 7,225,344,000 bytes. Total logical
transformer bytes rose from 85,656,876,608 to 91,677,996,608. Tracked
peak transformer payload fell from 1,565,599,296 to 583,758,336 bytes.
The two private buffers together hold at most 86,704,128 bytes. The
diagnostics are outside the timed series. Logical reads can be served
by the OS file cache. Storage performance may affect the result.

All 20 generations including warmups, diagnostics and controls matched
the published latent and PNG. All low-memory runs reported 1,208
MPSGraph FP32 Q4 calls. The B fill read 91,677,996,608 bytes. Its hit
read 65,535,917,120 bytes and preserved the table file. The failed save
retained scales and read 85,656,876,608 bytes. Performance with caching
off retained lazy modulation, 1,200 NAX and eight MPSGraph calls and
85,656,876,608 bytes. The unavailable-cache branch is unchanged and
was not forced. Each build passed 31 CTests and 151 Python tests.

[Raw samples, read profiles and controls](../benchmarks/results/m5-max-36gb-dit-no-modulation-cache-v1.json)
