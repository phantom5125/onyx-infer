# Measure DiT scale residency across six passes

2026-12-17 · [#76](https://github.com/phantom5125/onyx-infer/issues/76)
· baseline ee87711 · two candidates

The previous [low-memory text study](contract-low-memory-text-scales.md)
measured a 26.589 s launcher wall, 21.252 s DiT and 6.392 GiB process
tree peak for the seed-42 1024² teapot. DiT alone peaked at 6.346 GiB.
Can serial DiT reduce both peaks without a measurable time penalty?

Use M5 Max 36 GiB, Release, explicit low-memory, zero weight budget,
serial reads, no graph batching, warm modulation, dense attention and
FP32 VAE. Preserve H3 W4S64, all six evaluations and refiner retention.
Compare A retaining all scales, B evicting FC1 and C evicting all four
main-block projections after each completed block. Expect 59,514,797,120
logical DiT bytes for A and increases of 2,408,448,000 and 6,021,120,000
for B and C. Check live cache payload and cumulative physical peak
per pass in separate probes. Run CTest and pytest before measurement.

Measure untraced complete generations in ABCCBA, BCAACB and CABBAC
order. Use the median of three within-block medians. Require release
PNG and latent SHA-256, 1,208 MPSGraph FP32 Q4 calls and predicted
reads. Exclude whole blocks with overlapping native jobs or positive
swap growth. Repeat the series if any arm's wall spread across block
medians exceeds 5% (max / min − 1). Require lower DiT and tree peaks
in every block. Compare wall and DiT penalties with the larger of the
baseline and candidate spreads for each metric. Retain current policy
if either exceeds that noise band. Report seconds per GiB saved and
limit conclusions to this hardware and workload.

## Selection and final check

Both probes met the gates. C had the larger peak reduction. It also
lost all three wall blocks by small amounts. Repeat A vs C using
unmodified ee87711 and the production change without instrumentation
in ACCA, CAAC and ACCA order. Apply the same gates independently.
Check cold modulation fallback and performance priority separately.
Restrict activation to warm, text-only 1024² low-memory MPSGraph
requests with serial reads and no weight cache on M5 Max 36 GiB.

## Reproduction

Apply the [probe patch](../benchmarks/patches/dit-scale-ee87711.patch)
to a separate checkout of ee87711. For the final comparison use stock
ee87711 and the candidate runtime without this patch. Build each in
Release with MLX and compiled Metal as in the [release
instructions](../docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release).
Use the same H3 W4S64 model directory for all runs.

```bash
ctest --test-dir .build --output-on-failure
.venv/bin/python -m pytest
prompt="$(.venv/bin/python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')"
.venv/bin/python -m onyx.native --priority low-memory --models artifacts/models/h3-w4 \
  --native-bin .build/onyx-native --output .build/teapot.png --width 1024 --height 1024 \
  --prompt "$prompt" --seed 42 --measure-dit --modulation-cache .build/scale-cache
```

Warm each binary once. Only in the patched binary, leave
`ONYX_TRIAL_DIT_SCALES` unset for A and set it to `fc1` for B or
`all` for C. Use `ONYX_TRIAL_SCALE_TRACE=1` only for separate probes.
The [release runner](../benchmarks/run_release_benchmarks.py) clears
ONYX variables. If using its `measure` helper for the trial, inject
only these variables after filtering. For final replays use unmodified
`measure` with a distinct cache directory per binary. The runner
samples the launcher and its descendants via its footprint monitor. The DiT
peak comes from macOS time -l. Sampling may miss a short-lived peak.

## Pass boundaries

Each probe logs the DiT task's current and lifetime peak physical
footprint, cached scale tensor bytes, cumulative store reads and Metal
allocation before sampling and after each step's autorelease pool.
Pass zero includes 48,168,960 refiner scale bytes. In each arm the
scale payload after pass one stayed constant through pass six.

| Warm probe | Scale bytes after pass 1 | Peak through pass 1 GiB | First pass reaching final peak | Final peak GiB |
| --- | ---: | ---: | ---: | ---: |
| A | 1,252,392,960 | 6.307 | 2 | 6.330 |
| B | 770,703,360 | 5.867 | 5 | 5.908 |
| C | 48,168,960 | 5.235 | 3 | 5.252 |

A is already within 24 MiB of its maximum by the end of pass one.
Evicting only on pass six would leave that earlier peak intact.
These are single diagnostic runs. Live cache bytes and Metal
allocation counters measure different quantities from task
footprint. Subtracting one from another cannot isolate graph workspace.

## Episodes 1 and 2 · 2026-12-17

| Trial | Wall s | DiT s | Tree GiB | DiT GiB | Logical DiT bytes | Extra wall s / GiB saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 26.686 | 21.354 | 6.394 | 6.378 | 59,514,797,120 | — |
| B | 26.792 | 21.481 | 5.954 | 5.928 | 61,923,245,120 | 0.242 |
| C | 26.798 | 21.455 | 5.289 | 5.237 | 65,535,917,120 | 0.102 |

B saved 6.87% of tree peak. C saved 17.27%. Wall rose 0.40% and
0.42% respectively and DiT rose 0.60% and 0.47%. The respective
wall spreads for A/B/C were 0.75/1.04/1.24% and DiT spreads were
0.86/1.31/1.32%. Both peaks fell in every block for B and C. B remains
an experiment because C saved more memory at a similar median wall.
Read counts are logical byte totals. File cache behavior can change
the time penalty on other machines.

## Final build · 2026-12-17 · accept C for the measured path

| Median | Stock A | Final C | Change |
| --- | ---: | ---: | ---: |
| Tree peak GiB | 6.383 | 5.291 | −17.12% |
| DiT peak GiB | 6.372 | 5.266 | −17.35% |
| Wall s | 26.591 | 26.815 | +0.84% |
| DiT s | 21.210 | 21.505 | +1.39% |

Both peaks fell in all three blocks. The request traded 0.205 s of
wall time per GiB of tree peak saved. DiT traded 0.267 s per GiB of
child peak saved. C was slower in two blocks. The changes fit within
the observed wall spreads of 0.45% / 1.32% and DiT spreads of 0.53% /
1.71% for A / C. A small latency penalty remains plausible.

All 18 trial and 12 final timed samples reproduced the release PNG and
latent with 1,208 MPSGraph Q4 calls and the predicted read counts.
There were no exclusions, detected competing native stages or swap
changes. Both final-series cache misses read 85,656,876,608 bytes.
A separate performance replay retained 59,514,797,120 bytes of reads,
1,200 NAX and eight MPSGraph Q4 calls and both release hashes. These
checks cover fallback behavior only. No new policy for cold starts,
other devices or memory sizes, reference edits or other resolutions.

[Traces, raw samples and control replays](../benchmarks/results/m5-max-36gb-dit-scale-residency-v1.json)
